# 配置与 Device（C3.10 / C3.10.1）

本项目保持按领域分配置，不使用 Giant Config、Hydra 或 DeviceManager。配置文件是普通 Python；内部控制单位为 m、s、rad，用户角速度 CLI 使用 deg/s 后立即转换为 rad/s。

## Device 语义与来源

`--device` 复用 Isaac Lab 2.1.1 `AppLauncher.add_app_launcher_args()` 的标准参数，表示 **PhysX simulation / simulation tensor / DLS compute device**。项目只校验 `cpu`、`cuda` 或 `cuda:N`（非负整数）语法，不强制 GPU index、不自动 fallback。不存在的 GPU 由框架/运行环境报错。

`cpu`：CPU physics 和相关张量；`cuda`：由 AppLauncher 选择的 CUDA GPU，本机为 GPU 0；`cuda:0`：显式 GPU 0；`cuda:N`：显式第 N 个 CUDA GPU。真实 device 由启动 `[DEVICE]` 日志和 articulation tensor 读回记录。**CPU physics ≠ CPU-only Isaac Sim**：GUI、RTX renderer、RGB-D Camera 仍使用 GPU。本轮不增加 renderer-device、physics-gpu、policy-device 等独立入口，renderer 沿用 AppLauncher/Isaac Sim 行为。

权威链路：CLI/AppLauncher args → `SimulationCfg(device=args.device)` → `SimulationContext` → Articulation/RigidObject/Sensor → control 和 DLS tensor。Articulation 从 Physics SimulationManager 取得 device；Camera 的 SensorBase 从 SimulationContext 取得 device。DLS controller 和所有输入 tensor 使用 `robot.device`，输出经过显式 host readback 后交给现有 q_cmd backend；Gripper 和 Base 写入使用 robot tensor device。

FK/Jacobian 的 URDF 几何、SciPy Rotation、OBB、安全几何、PhysX contact callback 分类、配置、JSON 和日志继续在 host/NumPy 运行。向 DLS 的小型 tensor 明确转换到 simulation device，向日志/几何的 `.detach().cpu()` 是有意 readback，不是隐藏 CPU simulation。当前单机器人人工控制/例程会发生这些小型 host 往返；未来并行 RL 不能直接将此诊断/teleop 流程当作 GPU rollout 实现。

## 当前笔记本的开发 Device（C3.10.1）

当前开发机为 Lenovo Legion Y7000P 2020、i7-10875H、约16GB RAM、RTX2060 Laptop 6GB。资源快照确认 Swap 为 0；本轮不创建 Swap、不调 driver、renderer、texture budget、Camera resolution 或 PhysX buffer。

本机日常 **GUI、Camera preview、manual teleop、scene development、普通功能调试推荐显式 `--device cpu`**。这是 CPU physics/tensors，GUI/Camera 的 RTX rendering 仍使用 GPU。项目已有 standalone default 为 cpu，本轮不更改 device 默认或 CUDA 传播架构。

用户已观察到 CUDA physics + GUI + Camera 组合卡顿、视觉异常及 preview 延迟，而相同开发场景切换 CPU physics 后恢复。GPU physics、RTX 和 Camera 竞争显存/host RAM 是待验证的资源假设，**不能直接把这些现象写成已经确认的 OOM**。本轮接触语义测试不启用 Camera，优先 headless；轻量 CUDA 自动化稳定与较重 GUI/Camera 组合不适合本机日常工作流可以同时成立，不推翻 C3.10 的已保存 automated smoke。

服务器仍推荐 `cuda:N`，未来 simulation/tensors/policy 使用同 device；3070Ti 8GB 和3090 24GB 需要各自 benchmark，优先在3090进行完整高负载验证。本轮不连接服务器、不实现 RL/distributed training，也不以降低模型/相机/碰撞基线来迁就本机。

C3.10.1实测：CPU与cuda:0均完成15个headless、无Camera接触/全零参考用例。GPU初始占用99/6144 MiB；CPU运行显存采样峰值250 MiB，CUDA峰值2416 MiB。CPU期间RAM available最低8.05 GiB，CUDA最低6.69 GiB；均无OOM、allocation/device failure、长时间stall或NaN，contact随motion更新并在retreat后LOST/CLEAR。CUDA最长单步约0.38 s；45 s physics-heartbeat/150 s startup guard未触发。这些资源数字是2 s周期采样，不等同于精确的瞬时峰值。

因此本机**无Camera、headless、单机器人tabletop contact diagnostic**可以产生可靠CUDA semantic evidence；不标记为LOCAL CUDA RESOURCE LIMITED，也不推翻C3.10 automated CUDA smoke。另一方面，本轮没有重新运行用户已观察到异常的CUDA+GUI+Camera高负载组合，不能冻结其VRAM预算或确认OOM根因，更不能以轻量诊断通过保证该交互组合稳定。服务器完整GUI/Camera及并行负载benchmark仍待验。

诊断只提供一次性resource采样和worker heartbeat guard；没有常驻monitoring framework、自动fallback、Swap创建或renderer优化。审计汇总：[20261003_134033_198657/summary.json](../../generated/evidence/contact_semantics_audit/20261003_134033_198657/summary.json)，历史3mm解释见[COLLISION_WORKSPACE.md](COLLISION_WORKSPACE.md#c3101-contact-semantics-audit)。

## GPU contact 数据入口

首次 cuda / cuda:0 测试发现：默认 GPU tensor pipeline 下 Python `subscribe_contact_report_events` 无事件，导致四轮支撑检查失败。关闭 `/physics/suppressReadback` 虽恢复 callback，但 SimulationManager 的 tensor device 变为 CPU；该探针明确不用于 CUDA 验收。用户随后明确授权补齐最小 GPU contact 后端。

`scene/gpu_contact_reports.py` 使用官方 PhysX `RigidContactView.get_contact_data(dt)`，在 GPU 保持 simulation/tensors、按步显式读取真实 contact count/point/normal/separation，转换成已有 ContactObservation 和任务 callback 的输入；分类、Base normal filter/retreat、Arm stop/hold 不另建一套。只设置 adapter 的 512 contact points readback 容量，耗尽时停止；不调 PhysX scene buffer 或 physics。

Isaac Sim 4.5 GPU API **只提供 sensor body 与 filter 身份**；直接按 wheel collider 创建 GPU sensor 有“不支持 GPU collider contact info”警告并返回零。单 collider body 可以解析到唯一既有 collider；动态 Target 使用 rigid-body filter，静态障碍物使用既有 collider filter。合并 root 的四轮 ground 接触点及由 normal/separation 得到的接触面端点，在现有 wheel OBB（2 mm 数值容差）中唯一匹配才标为 support，否则使用非 wheel representative 并保守标为 robot_ground。其他合并 root 接触采用同一 body 的非 wheel representative，分类仍是 base_*；不把这个路径宣称为 GPU 返回的精确 collider handle。事件带 `GPU_CONTACT_TENSOR`、sensor_body、identity_resolution。GPU 支撑身份是几何关联，CPU callback 的原始 collider 身份路径保持不变。

本轮发现的数值差异：GPU manual_safe 桌沿测试首次接触后立即零速，随后原 normal filter 保留横向切向分量，1 s 内 planar displacement=3.91 mm，超过历史诊断 3 mm 阈值。该失败证据保留；不修改安全过滤、physics 或既有验收阈值，也不把它报告为 PASS。task profile 的低速实接触回归另行记录。

GPU FOUND/PERSIST/LOST 根据每 physics step 的真实 patch 集合变化形成；不会凭几何预测生成 contact。该入口面向当前单机器人 infrastructure，未来并行训练应直接保留 GPU contact tensor，而不是每步用 Python report/log。

## 配置分层与实际优先级

有 CLI 的参数：**显式 CLI override → 项目默认 → 未覆盖的 Isaac Lab framework default**。没有 CLI 的领域参数直接由相应 config/资产定义。不从文档、JSON evidence 或运行时测量反向生成配置；Camera calibration source 字符串仅为来源记录，运行时使用已录入常量，不读取用户 home 路径。

| 领域 | 权威来源 | 当前设置 / 处理 |
| --- | --- | --- |
| Simulation | `config/simulation_cfg.py`、GUI 的 SimulationCfg | standalone 默认 cpu；dt=1/120 s；performance preset；CLI --device / --rendering_mode 覆盖 |
| Robot asset | `assets/mobile_manipulator_cfg.py`、正式 URDF/USD | 初始 root pose、驱动继承、几何、质量、机械 joint limits；不复制测量值到 config |
| Arm | `config/arm_control_cfg.py` | joint order、home、开发速度 π/4 rad/s、Cartesian 两种速度和既有 reject 阈值 |
| Base | `config/base_control_cfg.py` | body vx/vy/wz bounds=1.5/2.0/1.5（m/s、m/s、rad/s） |
| Gripper | `config/gripper_control_cfg.py` | g∈[0,1]；q_driver=0.85×(1−g) rad；open reset；mimic 工程基线不变 |
| Camera | `config/camera_cfg.py` | named profile、640×480、1/30 s、clip .02–10 m、Z-depth、intrinsics、光学 frame、candidate mount |
| Camera tutorial | `config/camera_demo_cfg.py` | profile 对应 observation pose 的 joint5；不是 robot home |
| Scene | `scene/scene_cfg.py`、`scene/tabletop_scene.py` | named preset 和共用 builder；几何、质量、friction/restitution、initial poses、central region metadata |
| Safety | `scene/runtime_base_safety.py`、`scene/base_table_safety.py`、`scene/contact_observation.py` | manual_safe/task/legacy；距离、近接触速度、rearm 和 contact categories 已集中，保持原位置 |
| Teleop | Arm config、`teleop/keyboard.py` | Arm speed 仅人工请求速度；Base 初速 .20 m/s / .40 rad/s，最低 .02/.05 可 CLI 覆盖；键位是 UI contract，保留代码定义 |
| Runtime | `config/runtime_cfg.py` | localhost:49321、2 s I/O、4096 bytes、128 pending、.5 s 默认 lease / 5 s 上限、.05 s polling；server 与 client 共用 |
| Task | `tasks/ground_truth_grasp.py` 等 | 抓取 offset、clearance、lift、tolerance、等待步骤保留 task-specific；共用 simulation dt、runtime device |
| Diagnostic | `tools/diagnostics/` | probe 速度、fixture、采样窗、验收阈值是 diagnostic-only；不提升为 global RL 配置 |

场景配置保持在现有 scene 领域；Safety 常量已集中，无需搬文件。灯光 intensity=3000、桌面/target visual color、GUI 窗口/视角只在各自 builder 定义一次，保持现有视觉基线；不新增无实际需要的 lighting config。

## Simulation 与 framework defaults

项目显式设置 dt=1/120 s，并在 GUI 每次 `sim.step(render=True)` 渲染；Camera 按 simulation time 的 1/30 s 更新，preview 不更改传感器分辨率/周期。`render_interval=1`、gravity=(0,0,−9.81) m/s²、PhysX TGS/scene basics、Fabric 和 solver/buffers/CCD/stabilization 等沿用当前 Isaac Lab 默认及资产 authored 设置，没有额外调优或暴露成 CLI。GUI 继续要求非 headless、HEADLESS=0/LIVESTREAM=0；已有 standalone diagnostics 的 headless 行为保持。

DLS 继续使用 pose command、absolute mode（外层 teleop 才累计增量），`lambda_val=0.01` 保持 Isaac Lab 的方法默认，没有另建一份项目 damping 参数。

AppLauncher 的 framework device 默认为 cuda:0、SimulationCfg 的 dt 默认为 1/60 s、renderer preset 默认为 balanced；本项目 standalone 明确覆盖为 cpu、1/120 s、performance，保留历史兼容。更改 device 不改变 Common Action 或项目 dt。

## Teleop 默认值与历史验收

当前真实默认 **linear=0.10 m/s、angular=30 deg/s（0.5235987756 rad/s）**。linear 已在用户作者 xiangchen0513 的 C3.8 commit `f3f689e` 中提交；angular=30 在 C3.9 commit `e082f11` 中提交。Git 只能证明提交作者和版本，不能确定每行是谁在编辑器中修改。

C3.8/C3.9 完整人工验收使用 0.03 m/s / 10 deg/s；不能把那些验收当作当前较快默认的验收。本轮默认 smoke 独立记录请求与实际位移，仅覆盖短时安全空旷姿态，不宣称全部桌边构型都稳定。仍受现有 joint command speed、tracking reject、joint limits 和 contact stop 限制；不建立多档速度系统，不静默降速。

`--arm-cartesian-speed` 输入 m/s，`--arm-cartesian-angular-speed-deg-s` 输入 deg/s；永久默认在 Arm config，CLI 单次覆盖。不改变 RL/Common Action：Arm 仍 q_cmd[6] absolute rad，Gripper 仍 g∈[0,1]，Base 仍 body [vx,vy,wz]。

## Camera / Scene / Safety

Camera 全局默认仍 `sim_default`（历史兼容）；task 推荐显式 `real_intrinsics`；`real_extrinsics_candidate` 仍是未经验证的 diagnostic 候选。offset/mount、intrinsics、零 distortion 假设、depth 定义和推荐 observation pose 未变。Preview 自动开启 AppLauncher camera rendering。

tabletop40/occlusion40/wide 仍是 named configs：顶面 .40 m，X 深 .60 m，Y 宽 .80/1.60 m，target .05 m cube/.10 kg，原 occluder 和材料/初始 pose 不变；不把所有 scene 参数做成 CLI。

manual_safe：.04 m 内 surface speed 限 .02 m/s；task：无 pre-contact slowdown；legacy：保留旧桌前沿 guard（.12 m clearance / .15 s prediction）。接触分类和 first-contact → stop worsening → retreat 保持；Arm first unsafe contact → actual-q hold。C2 task staging 局部调用旧 guard 复现已验收停点，正常人工 runtime 不因此启用 legacy guard。lease/focus/reset priority/latest-wins queue 语义不变。

## Diagnostics 与服务器迁移

当前 GUI 驱动的 diagnostics 自动继承同一 device。`check_arm_target_pose` 支持 device；已有 AppLauncher 参数的 primitive diagnostic 修复了 CLI 与 SimulationCfg 不一致。历史 `diagnose_beta2_contact` 的 full-contact-report 实验仅支持 CPU，显式拒绝 CUDA，避免把空 callback 误当无接触；当前 GPU 接触回归走 GUI 的最小 tensor 后端。历史 Beta/nonzero/hold/mimic/joint-velocity investigation 固定 CPU 的脚本保留为历史 CPU 实验，不声称它们是 CUDA 回归入口，不为本轮复活旧实验。

正式 runtime 通过 project_paths 相对项目根找资产，不依赖 /home/xiangchen 或 RTX2060 名称。离线模型生成脚本 `tools/model/generate_urdf.sh` 仍依赖本机 ROS workspace setup；USD 运行不执行它。URDF 中 mesh provenance 和 assets 关联层须随组件迁移，不重新导出模型。本轮不连接服务器。

本机只有一个 NVIDIA CUDA GPU；`cuda:1` 不运行，语法/传播支持 cuda:N，真实 cuda:0/cuda:1 运行留到服务器 B，分别以相同 GUI launch 命令更改 --device 核对 tensor readback、DLS、contact 与 Camera。

未来单 GPU training baseline：同一个 cuda:N 承载 Isaac Lab/PhysX、simulation tensors、policy/network，避免每 rollout step 跨 CPU/GPU 或 GPU0/GPU1 搬运 action/observation。双 GPU 优先 process 0→cuda:0、process 1→cuda:1，每 process 有自己的 simulation+policy；当前不实现 distributed training，也不拆 physics GPU0/policy GPU1。

Renderer GPU selection、multi-GPU rendering、大规模 RGB-D physics/renderer/policy benchmark、RL/action redesign、reward、observation freeze、C4、cleanup 和 v1.0 tag 均 DEFERRED。

## C3.10 证据

`generated/evidence/config_device_audit/` 中保存 config_audit.json、CPU/cuda/cuda:0 smoke 的 summary/log、Mission 回归及最终 summary。generated 本轮只统计、不清理；最终状态以该轮 summary 为准。

本轮汇总：[20261001_143923_000912/summary.json](../../generated/evidence/config_device_audit/20261001_143923_000912/summary.json)。CPU/CUDA 基础 smoke、GPU Stop/Play contact view 重建、CUDA Mission 01/02/03、task profile 四项实接触/退离均 PASS。额外 manual_safe 历史 3 mm 位移阈值检查仍为 FAIL；不将 C3.10 device 验收宣称为完整 C3.6 CUDA 验收，也没有放宽原条件。

> v1.0 历史证据政策：本文旧 generated 路径对应的 raw output 已在仓库外 pre-v1.0 archive 保留，可按 manifest 原路径查找；归档 SHA-256 与保留结论见 [V1_0_RELEASE.md](../version_log/V1_0_RELEASE.md)。

## v1.0 运行数据与仓库边界

GUI、Arm FK/Jacobian 和 Mission 的必要小型 reference 现位于 `description/runtime/`，路径集中在 `project_paths.py`。FK 文件逐项保留已验证的 joint，轮心映射为字节一致副本，遮挡测试只读取历史成功试验的几何字段；不修改 physics 或模型。正式运行不再依赖历史 generated 文件。generated 是可重建的模型/运行输出，历史日志、图像和轨迹按 v1.0 archive manifest 恢复。

模型重新导出仍需要 ROS 工作空间；`tools/model/generate_urdf.sh` 可用 `MOBILE_MANIPULATOR_ROS_SETUP` 指定 setup 文件，默认 `$HOME/ws_ros2/CarNavSim/install/setup.bash`。GUI 只读取现有 USD，不运行该流水线。发布/服务器迁移须携带完整 assets 输出及关联层；本轮没有重新导出或修改资产。

当前 Camera profiles、named scene、safety profiles 和两种 teleop 默认速度均保持。CPU 最终用户回归与 headless/no-Camera CUDA smoke 的正式发布记录见 [V1_0_RELEASE.md](../version_log/V1_0_RELEASE.md)。

## Safety-1 诊断与 Device

共享 ContactSafety 在 host 主线程维护，CPU callback 与 CUDA contact tensors 进入相同状态机；不修改 simulation/tensor device。新增 `--safety-1-check DIR --safety-1-suite contacts|mission01|mission02|mission03` 是开发验收参数，允许原 GUI execution chain 在 headless 模式复用；普通人工入口仍使用 GUI。无 Camera 的 headless 诊断不创建 appwindow/键盘订阅、不逐步 render；Camera 的 CPU regression 保留原 sensor/render 配置。实体 GUI 按键验收与程序化 key-handler 回归明确区分。

Arm 人工默认仍为 0.10 m/s、30°/s。新 contact fixture 使用独立低速 joint trajectory 和限步/超时，不修改这些默认。Base manual_safe/task/legacy 与接触前减速参数保持原值；关闭默认接触前减速留给 Safety-2。实际测试机硬件以各次 runtime.log 为准，不将其他机器的轻量 CUDA 成功等同于 RTX2060 Laptop 的 GUI+Camera 验收。
