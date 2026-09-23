# 移动机械臂 v0.1

## Git 与 VS Code

Git 仓库位于本目录。版本管理保留脚本、description 副本、README 和 VS Code 配置；`generated/`、`assets/` 为可重新生成的输出，已忽略，不会删除已有文件。

VS Code 选择 `env_isaaclab` 后，如果仍提示无法解析 `isaaclab.app`，是本机 editable 安装使用运行时 import hook，而静态分析需要明确源码路径。`.vscode/settings.json` 已将 `/home/xiangchen/isaac/IsaacLab/source/isaaclab` 加入 `python.analysis.extraPaths`。这里应指向包含 `isaaclab/` 包的目录，而非包内部。打开父目录 `projects/` 时使用父目录的 VS Code 配置（本机也已补上该路径）；单独打开本项目则使用本项目配置。修改后可执行 `Developer: Reload Window`。这些设置只帮助编辑器解析，不改变仿真运行环境；换机器时需要更新绝对路径。

Isaac Sim 的 `isaacsim.core.api.objects`、`pxr`、`omni.kit.viewport.utility` 位于扩展目录，也已加入编辑器搜索路径：`isaacsim.core.api`、`omni.usd.libs`、`omni.kit.viewport.utility` 对应的本机扩展根目录。扩展路径含版本号，升级 Isaac Sim 后需重新核对。运行脚本仍须先创建 AppLauncher/SimulationApp，再导入这些模块；extraPaths 不会在运行时启用扩展，也不应为解决编辑器提示另外 pip 安装同名包。

`isaacsim` 的普通顶层包和扩展目录中的 namespace 分布可能使 `core.api.objects` 仍被静态解析遮蔽。因此 `.vscode/typings/isaacsim-stubs/` 提供了 PEP 561 partial stub，仅声明本脚本使用的 `GroundPlane` 构造函数，签名依据本机 4.5 源码；父目录和项目的 `python.analysis.stubPath` 均指向这里。这是编辑器类型声明，不是运行库替代品，没有关闭 `reportMissingImports`。新增其他 objects 类时需扩充声明或重新检查编辑器的命名空间解析。

目的：完成 Xacro → 标准 URDF → Isaac Sim 4.5 USD → Isaac Lab v2.1.1 最小加载，检查底盘、四轮、xArm6、夹爪及安装关系。当前不开展 RL、控制器、真实麦轮动力学或参数优化。

## 源模型与工程结构

ROS 原工程只读，未修改：

- `/home/xiangchen/ws_ros2/CarNavSim/src/robot/mycar_description`
- `/home/xiangchen/ws_ros2/CarNavSim/src/robot/xarm_description`
- 包解析使用 `/home/xiangchen/ws_ros2/CarNavSim/install/<package>/share/<package>`。

沿用四个目录：`description/` 保存入口副本；`generated/` 保存 URDF、检查结果、日志和截图；`assets/` 保存 USD 及 importer 生成的关联层；`scripts/` 保存生成、检查、导入和加载脚本。

`description/car_with_xarm.urdf.xacro` 是源入口的原样副本。后续 Isaac 专用修改在此完成；修改 ROS 入口不会自动更新该副本，需要有意同步。`car.urdf` 是独立的纯底盘入口，完整模型并不 include 它，因此没有复制无用副本。

完整入口调用 `xarm_description/urdf/xarm_device_macro.xacro`，配置 `prefix=xarm_`、`dof=6`、`add_gripper=true`、`add_realsense_d435i=true`、`add_d435i_links=true`、`mesh_suffix=stl`。实际依赖包括：

- `_private_macro.xacro`、`common/common.link.xacro`、`common/common.material.xacro`。
- `xarm6/` 的 robot_macro、urdf、transmission、ros2_control、gazebo Xacro。
- `gripper/` 的 xarm_gripper_macro、urdf、transmission、ros2_control、gazebo Xacro。
- `camera/realsense_d435i.urdf.xacro`、`camera/realsense.gazebo.xacro`。
- `config/link_inertial/xarm6_type6_HT_BR2.yaml`。
- `config/kinematics/default/xarm6_default_kinematics.yaml`。

逐文件实际依赖见 `generated/xacro_dependencies.txt`；逐 mesh 路径见 `generated/urdf_validation.json`。控制/Gazebo 描述由原 Xacro 正常展开，没有启动 ROS 控制插件或传感器。

## 生成与检查 URDF

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
bash scripts/generate_urdf.sh
```

脚本依次 source `/opt/ros/humble/setup.bash` 和 CarNavSim `install/setup.bash`，使用系统 Python 运行 Humble xacro，失败立即退出。可追加 Xacro 参数，例如 `arm_xyz:="0.051 0 0.046436"`。不要手工编辑自动生成文件。

输出：

- 标准 URDF：`/home/xiangchen/isaac/projects/mobile_manipulator/generated/mobile_manipulator.urdf`。
- Isaac 导入专用：`generated/mobile_manipulator_isaac.urdf`。
- 树与资源检查：`generated/urdf_validation.json`、`generated/check_urdf.log`。

实测结果：35 links、34 joints、24 visuals；40 处 mesh 引用、25 个不同 mesh 文件全部存在且非空。`check_urdf` 成功。根为 `base_footprint`，通过 `base_fix` 向上偏移 0.075564 m 连接 `base_link`。四轮为 fixed joints；六个 `xarm_joint1..6` 存在。夹爪七个可视 link 存在。`xarm_world_joint` 虽有 world 字样，实际为 `base_link → xarm_link_base` 的固定安装关节，xyz=(0.051, 0, 0.046436) m、rpy=(0,0,0)，并非固定到世界。

## mesh 路径策略

标准 URDF 保留 `package://`。Importer 有 package URI 支持，但本次未把 ROS2 ament package share 的自动发现作为可靠前提：Isaac 独立 Python 环境不等于已 source 的 ROS 环境。

检查脚本通过 ROS ament 查找 package share，确认文件存在，再仅将 mesh filename 替换为解析后的绝对路径，写到 Isaac 专用 URDF。不修改 origin、scale、collision、mass 或 inertia。此次绝对路径导入已成功。

技术债：入口副本仍依赖 ROS 安装包中的官方 Xacro/YAML，导入专用 URDF 仍依赖本机 mesh 路径。将来可把实际依赖和 mesh 复制进项目内，保留许可证与上游版本记录，并改为项目相对路径。USD 迁移时至少要整体复制 `assets/`，不能只复制顶层 USD。

## USD 导入

```bash
conda activate env_isaaclab
cd /home/xiangchen/isaac/projects/mobile_manipulator
python scripts/import_usd.py
# 已有生成资产时，明确重建：
python scripts/import_usd.py --overwrite
```

输出：`/home/xiangchen/isaac/projects/mobile_manipulator/assets/mobile_manipulator.usd`，以及 `assets/configuration/mobile_manipulator_{base,physics,sensor}.usd` 关联层。

接口依据本机 `site-packages/isaacsim/extscache/isaacsim.asset.importer.urdf-2.3.10+106.4.0.lx64.r.cp310/` 中的 `scripts/commands.py`、`scripts/samples/import_carter.py`、`scripts/extension.py` 与测试源码，以及本机 Isaac Lab `sim/converters/urdf_converter.py`。使用真实的 `URDFCreateImportConfig` 和 `URDFParseAndImportFile` 命令。

参数对应：

| 要求 | 4.5 ImportConfig |
| --- | --- |
| 不合并固定关节 | `merge_fixed_joints=False` |
| 不固定底盘到世界 | `fix_base=False` |
| 关闭自碰撞 | `self_collision=False` |
| 读取原惯量 | `import_inertia_tensor=True` |
| 不从 visual 新建碰撞 | `collision_from_visuals=False` |
| 保留圆柱形状 | `replace_cylinders_with_capsules=False` |
| 米制 | `distance_scale=1.0` |
| 由加载场景创建 physics scene | `create_physics_scene=False` |

USD 实测包含全部 35 个 rigid body links、34 个 joints、40 个 mesh（含碰撞），缺失 link 为零。几何为实例，验证遍历包含 instance proxies。见 `generated/usd_validation.json` 与 `generated/import_usd_host.log`。

## Isaac Lab 最小加载

```bash
conda activate env_isaaclab
cd /home/xiangchen/isaac/projects/mobile_manipulator
python scripts/load_mobile_manipulator.py
```

或使用本地 Lab 启动器：

```bash
cd /home/xiangchen/isaac/IsaacLab
./isaaclab.sh -p /home/xiangchen/isaac/projects/mobile_manipulator/scripts/load_mobile_manipulator.py
```

默认保持 GUI 与仿真运行，关闭窗口退出。只创建地面、灯光和机器人，初始 root 高度 0.03 m。不配置 ArticulationCfg、控制器或任务环境。地面用本机 Isaac Sim `GroundPlane` API 直接创建，以免默认 GroundPlaneCfg 下载 Nucleus 资源。Lab API 对照本机 `scripts/tutorials/00_sim/spawn_prims.py`。

针对当前 RTX 2060 6GB / 16GB RAM 笔记本，加载脚本默认使用 `device=cpu`、`rendering_mode=performance`、关闭 multi-GPU，并请求较小的启动窗口/渲染尺寸。CPU 仅用于物理，GUI 渲染仍使用 GPU；Kit 视口布局可能覆盖请求的尺寸。需要时可显式传入 `--device cuda:0`，当前验收无需这样做。一次只运行一个 Isaac 实例，并确认前一次进程已退出后再启动。

有限步检查：`python scripts/load_mobile_manipulator.py --headless --steps 120`。
保存 GUI 初始视口：`python scripts/load_mobile_manipulator.py --screenshot`，输出 `generated/initial_view.png`。

已实测 headless 加载、reset、120 步成功，日志为 `generated/lab_load.log`。初始包围盒约 0.622 × 0.531 × 0.717 m，未见数量级缩放错误。GUI 检查时可先暂停时间线观察初始结构；运动后的姿态受未调动力学和默认关节驱动影响。

2026-09-19 GUI 验收已完成：CPU 物理/performance 配置输出 `LAB_LOAD_PASS`、`SCREENSHOT_PASS`、`LAB_STEPS_COMPLETE: 120`，见 `generated/lab_gui_lowmem.log`。`generated/initial_view.png` 显示初始底盘、轮子和安装于底盘上的机械臂。用户提供的 `/home/xiangchen/isaac/projects/image.png` 显示仿真后底盘倾覆、机械臂落地，并确认模型接入符合本轮目标。夹爪/link 完整性同时由 URDF/USD 结构检查支持；当前截图角度不足以逐个检查夹爪细节。倾覆先记为未校准动力学下的现象，不阻塞 v0.1，也不据单张图断定仅由质量导致或发生了车体弹性弯曲。

## 已知限制与日志

### 退出挂起修复（2026-09-19）

先前 GUI 测试虽然完成 120 步，但后台进程未退出，曾持续占用约 5 GB 系统内存和 967 MiB 显存；已定向发送 SIGTERM 关闭，确认进程消失、显存恢复约 101 MiB。不能仅用 `LAB_STEPS_COMPLETE` 判断进程退出成功。

本机 Lab `simulation_context.py` 的 `_app_control_on_stop_handle_fn` 在 STOP 时循环渲染直到 PLAY，关闭 Stage 也可能进入这个循环。单独设置 `app.close(wait_for_replicator=False)` 的测试仍超时。加载脚本现取消这一查看场景不需要的 STOP 订阅，在主循环处理暂停，并在 finally 中调用 `clear_all_callbacks()`、`clear_instance()` 后关闭 app，不等待未使用的 Replicator 作业。该处理引用了本机 2.1.1 的内部订阅字段，升级 Lab 时需复核。没有修改 Lab 安装源码。

正常使用：关闭窗口或在启动终端按 Ctrl+C。暂停/Stop 时主循环继续处理窗口事件，不再在 STOP 回调内无限等待。headless 2 步退出测试已返回退出码 0，记录于 `generated/exit_check_fixed.log`。旧测试 `generated/exit_check.log` 因超时返回 124，用于对比。GUI 退出仍应以进程是否消失为准。

GUI 2 步自动关闭测试也已返回退出码 0，日志为 `generated/exit_check_gui.log`，未触发 timeout。关闭按钮和 Ctrl+C 的人工交互行为未逐一自动验证。

需要限定测试最长时间时，可以使用系统 timeout（只作用于它启动的进程）：

```bash
timeout --signal=TERM --kill-after=10s 90s python scripts/load_mobile_manipulator.py --steps 2
```

若关闭前在 GUI 手工修改了场景，请先保存；超时兜底不是保存机制。

- 底盘几何/四轮位置为粗标定；质量、惯量、collision 未校准，原样保留。
- 四轮 fixed；没有真实麦轮接触物理，默认关节驱动未调参。
- 相机 optical frames、TCP 等空坐标系没有质量/惯量；导入器为它们补缺省小惯量，日志有 warning。这是 importer 行为，不是修改源 URDF。
- 夹爪 mimic joints 的独立速度限制被 importer 忽略，有 warning；本次只验证模型接入。
- mesh collision 的物理表示仍由 importer/PhysX 支持范围决定，不表示精确接触模型已验证。
- 有 D435i/Livox/IMU 描述或外观不等于传感器仿真可用。
- 沙箱内首次启动无法访问 NVIDIA 驱动并崩溃；获准在本机执行后成功，未重装或修改驱动/ROS/Isaac。`import_usd.log` 保留首次失败记录。
- 本机 Kit 有 `Documents/Kit` 目录创建/查找错误、弃用扩展等日志；未阻塞模型转换和 headless 加载，没有为此修改用户目录。
- 首次完整 GUI 卡死退出：内核在 19:26:24 明确记录系统内存 OOM 并杀死 Python。当时机器为 16GB RAM、无 swap，不能把退出简单归因为 6GB 显存。之前测试退出尚未确认就启动 GUI，存在进程重叠；后续采用单实例、CPU 物理和 performance 模式已成功。低负载 GUI 检查时采样显存约 1079 MiB，系统可用内存约 7639 MiB（瞬时值，不是峰值）。未修改 swap 或系统设置。
- 动力学稳定性、长期运行、控制性能和 sim-to-real 不属于本次验收。
