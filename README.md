# 移动机械臂 v0.1 / v0.2-alpha


当前正式仿真版本为 **v0.2-alpha**，资产为 `assets/mobile_manipulator_v02_collisionfix.usd`；已通过机械臂姿态保持条件下 1500 步基础静态验收。正式 pipeline 为同一 v0.2 URDF → merge-fixed import → 五个支撑 primitive 的显式 CollisionAPI postprocess → simulation USD。文件名保留 collisionfix 以保持引用稳定，该处理已是正式 pipeline，不再是临时测试补丁。v0.1、unmerged/merged 对照资产继续保留；下文早期失败记录是历史结果，最新验收见末节。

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

## v0.2-alpha：节点 B（URDF 已验证，USD / 静态测试待执行）

v0.1 tag 为 `69455f1`，工作分支为 `model-v0.2`。保留现有 v0.1 URDF/USD；不带参数的生成脚本仍输出原 v0.1 模型，已通过 XML 语义一致性检查。ROS 原始 description 和官方 xArm source 未修改。

### 实测数据与仿真假设

`description/measured_robot_params.yaml` 只记录实测数据和由实测导出的近似值：整车 28.5 kg，轮半径 0.0753 m、轮宽 0.042 m、轴距 0.372 m、轮距 0.478 m。轮心 `(±0.186, ±0.239, 0)` 与模型一致。机械臂安装实测推导约 `(0.051, 0, 0.0467)` m；保留现有 `(0.051, 0, 0.046436)` m。整车最大长度约 0.65 m 包含突出板材/附件，不用作底盘主体长度。

前后轴粗测为 11.15 / 14.2 kg，合计 25.35 kg，与总重不符；秤精度、测量高度和悬挂姿态可能影响读数。只作为测试姿态下整车重心略偏后的定性信息，没有据此推算底盘 COM。

`description/simulation_assumptions_v02.yaml` 单独记录仿真假设。现有 `base_link.STL` 顶点包围盒为 x=[-0.234545, 0.232800]、y=[-0.208938, 0.207038]、z=[-0.047000, 0.077568] m；不含独立 board/support mesh。取整后主体 collision box 为 **0.468 × 0.416 × 0.126 m**，中心 **(-0.001, -0.001, 0.0153) m**。它是主体外包络近似，填充了原 mesh 空隙，不代表精确板厚或附件分布。原 COM **(0.00900484767780804, 0.000409161698318949, 0.0280903129634715) m** 保持不变，位于 box 内且接近中心。

### 动力学和 collision 变化

新增质量只集中在 base_link：**1.63917314837347 → 14.4821233513759 kg**。质量预算使用审计的完整精度，而不是分组显示值的六位小数。base_footprint、board、support 原有各 0.01 kg 保留；其他所有 link 的 inertial 原样保留。

base_link 惯量以新质量及上述 box 尺寸按均匀长方体公式计算，关于保留的 COM、轴向与 link 一致。这是集中附件质量后的工程一阶近似，不是实测惯量。

| 分量（kg·m²） | v0.1 | v0.2 |
| --- | ---: | ---: |
| Ixx | 0.00454557603053735 | 0.228011377418512 |
| Iyy | 0.00160806164635089 | 0.283487564603182 |
| Izz | 0.00587474832565588 | 0.473179243633954 |
| Ixy | 7.2032881589211e-08 | 0 |
| Ixz | -3.92540639062701e-10 | 0 |
| Iyz | 6.16047622749092e-08 | 0 |

底盘主要 collision 从 STL 改为 box。四轮原本已有半径 0.0753 m、长 0.042 m 的 cylinder，但原 rpy=0 使其轴沿 z。v0.2 将四轮 collision 绕 x 旋转 π/2，使轴沿 y；轮心、visual、质量和惯量不变。轮 visual 的局部 y 包围盒约 0.078 m，比实测轮宽大，可能包含安装几何；接触圆柱采用实测 0.042 m，不以整个 visual 包围盒作为轮宽。Livox 仍为原 STL collision、IMU 仍为原 box；board/support 无 collision。xArm、gripper、相机 collision 保持原样。没有隐藏支撑体。

四轮继续 fixed，底盘视为刚体；不建立悬挂、麦轮滚子或底盘驱动。当前研究不需要悬挂/滚子接触动力学，未来倾斜误差覆盖不在本次实现范围。保留 fixed-link 层级，计划导入参数仍为 **merge_fixed_joints=False**；未启用合并变体。

### 生成与节点 B 验证

```bash
bash scripts/generate_urdf.sh --v02
python3 scripts/audit_mass.py generated/mobile_manipulator_v02.urdf \
  --compare generated/mobile_manipulator_v02_isaac.urdf \
  --output generated/mass_audit_v02.json
```

输出独立的 `generated/mobile_manipulator_v02.urdf` 和 `generated/mobile_manipulator_v02_isaac.urdf`，以及 `urdf_validation_v02.json`、`check_urdf_v02.log`。模型仍为 35 links / 34 joints，树结构及全部 mesh 路径检查通过。

| URDF 分组 | kg |
| --- | ---: |
| Chassis | 14.512123351376 |
| 四轮 | 0.972317070498 |
| xArm6（含基座） | 12.051640000000 |
| Gripper | 0.751429578126 |
| Sensor 已声明质量 | 0.212490000000 |
| 总计 | **28.500000000000** |

相对实测 28.5 kg，声明质量误差小于 1e-10 kg（0.000000% 显示精度）。`generated/v02_change_validation.json` 记录逐项比较：全部 visual 和 joint 不变、所有非 base_link inertial 不变、base COM 不变、box 惯量公式通过。轮子惯量仍为原 CAD 参数，未重新估计；新增附件的真实 COM/惯量尚无测量。

**当前验收边界：节点 B 仅验证 URDF。** 11 个无 inertial 的 frames 可能由 importer 补入默认质量，因此 28.5 kg 暂不能称为 PhysX 实际总质量。`assets/mobile_manipulator_v02.usd`、USD 实际刚体质量审计和无运动指令静态测试尚未执行；不得据本节宣称稳定性通过。下一阶段先以不合并 fixed joints 的版本导入，定位额外质量来源，再测试接触和姿态稳定性。

### 节点 C 前置审计：USD 已生成，实际质量超差（2026-09-23）

运行 `python scripts/import_usd.py --v02` 生成独立 `assets/mobile_manipulator_v02.usd` 及关联 configuration 层，仍为 `merge_fixed_joints=False`。35 个 rigid bodies / 全部 link 名称保留；未改动旧 USD。记录见 `generated/usd_validation_v02.json`。沙箱内 Isaac 启动崩溃；获准在沙箱外使用现有环境后导入成功、退出码 0，没有修改系统环境。

USD 显式 mass 属性合计 **28.500000073 kg**，但这不是运行时实际总质量。11 个无 inertial 的 frames 未写入有效 mass；其属性回退值 0 不能当作零质量刚体。用 `scripts/check_static_stability.py --mode audit --headless` 在 CPU PhysX 初始化后读取 articulation tensor 的 `get_masses()`，35 个 body 与 URDF 名称一一匹配，实际质量为 **38.670946879 kg**，较实测多 **10.170946879 kg（35.687533%）**。

| 无 URDF inertial 的 body | PhysX 实际质量 kg |
| --- | ---: |
| xarm_link_eef | 0.170946926 |
| xarm_camera_link | 1.000000 |
| xarm_camera_color_frame | 1.000000 |
| xarm_camera_depth_frame | 1.000000 |
| xarm_camera_left_ir_frame | 1.000000 |
| xarm_camera_right_ir_frame | 1.000000 |
| xarm_camera_color_optical_frame | 1.000000 |
| xarm_camera_depth_optical_frame | 1.000000 |
| xarm_camera_left_ir_optical_frame | 1.000000 |
| xarm_camera_right_ir_optical_frame | 1.000000 |
| xarm_link_tcp | 1.000000 |

其余 24 个有 inertial 的 body 质量与 URDF 在浮点精度内一致。逐刚体结果见 `generated/usd_mass_audit_v02.json`，运行记录见 `generated/usd_mass_audit_v02.log`。因此当前问题分类为 **importer / PhysX 缺失质量默认行为**，不能归因于 chassis/contact 或 arm actuator。

按“差异 > 0.3 kg 先定位并汇报”的约定，**C1/C2 尚未运行**。没有减少 base_link mass 补偿，没有改动 xArm/gripper inertial/collision，也没有自动启用 merge fixed joints。初始化日志未发现 PhysX Error/Fatal；有已知 Kit 用户目录创建/查找 Error，未阻止质量读取。这不构成长时间稳定性通过证据。Kit 关闭可能覆盖待抛异常的进程退出状态，因此不能用本次退出码 0 代替验收；质量 JSON 明确标记 `mass_gate_pass=false`。脚本已补充关闭前失败日志。

已准备的 C1/C2 脚本参数：CPU、dt=1/120 s、初始 root z=0.03 m、默认 1500 步；地面/灯光/初始 USD 相同。C1 首先使用已有六关节 acceleration drive，stiffness=625、damping=1、原始 target=0、maxForce=50/50/32/32/32/20，仅将六个 arm targets 指向初始 q，明确为 **test-only arm pose hold**，不是正式控制器。C2 在内存场景中将这六关节的 stiffness/damping/maxForce 置零，其他设置不变；不保存到 USD。两者都会先执行质量门槛检查，当前超差时停止。此脚本的完整轨迹采样和保持效果尚未经 C1/C2 实跑验证；后续处理 frame 质量问题后再执行，不提前宣称通过。

### merged 实验变体：结构与运行时质量验证通过（2026-09-23）

新增 importer 参数，复用同一脚本，不更改默认 unmerged 行为：

```bash
python scripts/import_usd.py --v02 --merge-fixed
python scripts/check_static_stability.py --mode audit --merged --headless
```

输出 `assets/mobile_manipulator_v02_merged.usd`，只将 `merge_fixed_joints` 设为 True；fix_base=False、self_collision=False、import_inertia_tensor=True、collision_from_visuals=False、replace_cylinders_with_capsules=False、distance_scale=1、create_physics_scene=False 均保持。没有修改 URDF 或质量，没有人为添加 frame 小质量，没有删除 frame 或后处理删除 RigidBodyAPI。对实验前 10 个已有资产/URDF 文件的 SHA-256 复核全部一致，清单见 `generated/premerge_asset_hashes.json`。原 unmerged v0.2 和 v0.1 资产继续保留。

| 验证项 | 结果 |
| --- | --- |
| Rigid bodies | 35 → **13**（Stage 和 PhysX runtime 均验证） |
| 非 fixed joints | **12/12**，URDF / unmerged / merged 名称集合完全一致，runtime DOF 集合一致 |
| 关键 frames | **17/17** 存在，全部在 merged 中作为非 rigid-body Xform 保留 |
| 最大初始 world translation 差 | **1.19775e-8 m** |
| 最大初始 world rotation 差 | **2.95756e-6°** |
| 几何 | **24 visual + 22 collision** 全部保留，逐形状匹配通过 |
| 最大世界坐标几何点差 | **1.15981e-8 m** |
| PhysX runtime mass | **28.500002097338 kg** |
| 与 28.5 kg 差异 | **+0.000002097338 kg**（浮点量级），≤0.3 kg gate 通过 |

frame 验证对象包括 base_link、四轮、xarm_link_base、EEF、TCP、camera link 和全部 8 个 camera/optical frames。世界位姿比较基于两个独立 USD 的相同初始关节姿态；阈值为平移 1e-5 m、旋转 1e-3°。merged 改变 prim 路径，例如 wheel frame 位于 `/car_with_xarm/base_footprint/base_link/front_left_link`，TCP 位于 `/car_with_xarm/xarm_link6/xarm_link_eef/xarm_xarm_gripper_base_link/xarm_link_tcp`。后续代码需使用新路径，不能继续把 frame 路径当作刚体路径。

`validate_merged_usd.py` 排除 visuals/collisions 目录中的同名几何容器后匹配真实 link frames；首次导入后的验证曾因这些同名容器误报歧义，已修复并只读复核通过。原导入日志保留该次校验失败；最终结果以 `generated/merge_fixed_frame_validation_v02.json` 和 `generated/usd_mass_audit_v02_merged.log` 为准，没有为修复检查器重建或改动 USD。

几何检查遍历 instance proxies：mesh 比较拓扑和所有世界坐标顶点，box/cylinder 比较类型及转换后的尺寸/轴向采样点；逐项记录碰撞属性和前后路径。四轮 visual 与四个 Cylinder collision、主底盘 Cube collision 均保留。D435/camera stand 的 visual/collision 从 xarm_link_eef 并入 xarm_link6；xArm 和 gripper 的 visual/collision 全部保留。

原来 camera/optical/TCP 的 **10 个 1 kg** 不再产生。xarm_link_eef 不再是独立刚体，其 **0.170946926 kg 隐式质量也不再产生**，没有把该值加到 link6。合并后 xarm_link6 实际质量 **0.711560011 kg**，对应原 link6 的 0.17 kg + gripper base 的 0.54156 kg。根刚体 base_footprint 汇总底盘、车轮、传感器及 xArm 基座质量，约 **18.396932602 kg**。所有 13 个运行时 body 均与固定关节归属下的 URDF 声明质量和一致，仅有浮点误差。

这不是相机/支架独立真实惯量已知的证据：其几何保留，但 URDF 未声明的附件质量未作为单独分布加入；整车总重仍由现有 base_link 集中质量预算覆盖。这属于 v0.2 的质量分布简化，没有修改官方 mass/COM/inertia。

运行时逐 body 质量及聚合来源见 `generated/usd_mass_audit_v02_merged.json`；USD 清单见 `generated/usd_validation_v02_merged.json`。本次 PhysX 初始化日志无 PhysX Error/Fatal，仍有既有 Kit 用户目录创建 Error；进程已结束，没有改系统配置。

静态脚本现支持 `--merged`，按 URDF fixed 链归属审计质量，检查 12 个 runtime DOFs；不再要求 wheel 是 articulation body。merged 模式暂时禁用 minimum_wheel_collision_z 检查（输出 null），保留 root 严重下沉检查、姿态/高度/漂移/弹跳/NaN/关节保持指标；该粗略 root 检查不能替代精细穿透检测。

**建议将 merged 作为后续 v0.2 simulation 候选。尚未正式替换默认资产，且本轮按要求没有运行 C1/C2；静态稳定性仍待验证。**

### C1/C2 静态测试：均失败，暂不能作为验收通过的 simulation asset（2026-09-23）

本轮未改 URDF/USD、质量、惯量、轮子 joint、collision、drive 参数或底盘控制。先重新运行 merged audit smoke test，质量为 **28.500002097338 kg**，gate 通过。随后分别运行 C1/C2：CPU physics、performance/headless、dt=1/120 s、1500 步（12.5 s）、GroundPlane、初始 placement=(0,0,0.03)，fix_base=False。

```bash
python scripts/check_static_stability.py --mode audit --merged --headless
python scripts/check_static_stability.py --mode C1 --merged --steps 1500 --headless
python scripts/check_static_stability.py --mode C2 --merged --steps 1500 --headless
```

C1 在 reset 后读取当前 q 并设置 targets，实际 q 接近零但不是硬编码回零；USD acceleration drives 625/1 及 maxForce=50/50/32/32/32/20 均保留。运行时 tensor 读取到 stiffness≈35809.863、damping≈57.29578（与 USD angular 属性存在角度单位换算），targets 已逐项验证等于初始 q。C2 只在内存中把六个 arm drive 的 stiffness/damping/maxForce 置零，运行时读回也全部为零；gripper drives 未修改。两组 reset 后 root pose 相同。初始记录 z=0.027956218，而 spawn z=0.03，区别来自 reset 初始化期间的 settling/仿真推进。

| 指标 | C1 | C2 |
| --- | ---: | ---: |
| 完成 steps | 1500 | 1500 |
| initial root xyz (m) | (-0.000000006, -0.0000000002, 0.027956218) | 同左 |
| final root xyz (m) | (0.099395663, -0.039258003, 0.048561409) | (0.109144017, -0.013229366, 0.034202337) |
| initial rpy (deg) | (0,0,0) | (0,0,0) |
| final rpy (deg) | (90.517439, -16.358991, -85.600441) | (90.612233, -35.810139, -83.255046) |
| max abs roll (deg) | 117.775768 | 106.161501 |
| max abs pitch (deg) | 79.128808 | 72.666859 |
| max root z deviation (m) | 0.141289338 | 0.143554598 |
| 最后 5 s xy drift (m) | 0 | 0 |
| 最后 5 s rotation (deg) | 0 | 0 |
| 最后 5 s z range (m) | 0 | 0 |
| 最低 wheel cylinder 几何点 z (m) | -0.330724713 | -0.332841547 |
| max arm deviation (deg) | 6.204856 (joint6) | 46.367310 (joint5) |
| tipped | 是 | 是 |
| sustained translation / rotation | 否 / 否 | 否 / 否 |
| persistent bouncing / flying | 否 / 否 | 否 / 否 |
| ground penetration | 是 | 是 |
| NaN / Inf | 否 | 否 |
| PhysX Error / Fatal | 未发现 | 未发现 |
| 验收 | **FAIL** | **FAIL** |

最后 5 秒的零变化表示倾覆后停住/休眠，不能当作站立稳定通过。初始 quaternion xyzw≈(0,0,0,1.000000119)，最终 C1=(0.447814226,-0.551176071,-0.399251878,0.579883754)，C2=(0.361990750,-0.610979021,-0.281213462,0.645435035)。完整精度记录在 JSON。

| joint | C1 最终变化° | C1 最大偏差° | C2 最终变化° | C2 最大偏差° |
| --- | ---: | ---: | ---: | ---: |
| 1 | -0.255560 | 1.547162 | -28.077168 | 35.506216 |
| 2 | 0.037895 | 2.190090 | 7.434820 | 8.172723 |
| 3 | 0.032548 | 0.689531 | -2.646145 | 11.000029 |
| 4 | 0.412537 | 2.422652 | 43.524264 | 43.691573 |
| 5 | 0.057194 | 1.629186 | 23.769144 | 46.367310 |
| 6 | 0.017258 | **6.204856** | -43.215471 | 43.817040 |

**失效时序及判断：** 两组在第 10 步（0.0833 s，相对 reset 后记录起点）root 已低于 -0.02 m，此时最大 arm 关节变化分别只有 3.47e-9° / 7.69e-9°。C1 第 45 步达到 roll/pitch>45°；joint6 最大 6.20° 出现在第 153 步、已倾覆之后。因此 hold gate 严格失败，但不能把早期下沉归因于 arm 自由垮下，更不能据此直接调 stiffness/damping/maxForce。target 设置已验证。C2 第 17 步 joint2/3/4/6 首次超过 1°，第 52 步倾覆；无保持时有明显被动关节运动与下垂，但与整车坠落/接触耦合，不是独立正常支撑下的重力实验。

EEF 世界 z：C1 从 0.261956 m 到 0.117666 m；C2 到 0.061823 m。EEF 相对 root 的 z：C1 从 0.234000 m 到 0.233700 m；C2 到 0.195580 m，说明 C2 确有额外机械臂构型变化。arm collision mesh 世界最低点进入地面附近（C1 最低约 -0.003284 m，C2 约 -0.003359 m），支持倾倒后机械臂触地的判断，但没有采集接触力，不能作精确 contact pair 证据。self_collision=False，arm/chassis 之间未启用自碰撞响应，也没有将几何重叠误报为物理碰撞。

**主要疑点为 importer 的 primitive collision / ground contact。** 只读 USD 检查发现底盘 `/base_footprint/collisions` 使用 PhysicsCollisionAPI + PhysicsMeshCollisionAPI + **PhysxMeshMergeCollisionAPI**，approximation=convexHull；其 collection 收集这个目录。但主底盘 Cube、四轮 Cylinder 自身没有 CollisionAPI。本机 `omni.usd.schema.physx/plugins/PhysxSchema/resources/generatedSchema.usda` 第 758 行起描述此 API 合并 collection 中的 meshes；Cube/Cylinder 不属于 Mesh。结合早期自由下沉和后续 mesh 接触，强烈怀疑主体 box / 轮子 cylinder 未成为有效 PhysX 支撑碰撞形状。尚未直接枚举 PhysX cooked shapes，故此为有证据支持的待确认根因，不宣称已完成修复。

先前 merged 验证只证明几何存在、位姿一致；检查器把父级 CollisionAPI 视为碰撞几何归属，未验证 primitive 最终是否形成 PhysX shapes。此次明确暴露该验证盲点，不能再据“22 collision 几何保留”推断全部接触可用。本轮未修复 collision，未补偿 mass/inertia，未调 actuator。

wheel 最低点现通过已验证的 fixed wheel frame 与 runtime root pose 重建并计算精确圆柱支撑高度，不需要增加 wheel rigid body。它是几何穿地指标，不证明存在有效 contact shape。`scripts/analyze_static_results.py` 只读 USD 和轨迹补充运动时序、mesh 地面接近程度与日志分类，不运行仿真，不修改资产。

输出 `generated/static_C1_v02_merged.json`、`static_C2_v02_merged.json`、对应 `_trajectory.npz` 和 `.log`；额外汇总 `static_comparison_v02_merged.json`。第一次 C1 完成 1500 步后遇到 JSON NumPy bool 序列化错误，修复后按相同条件重跑；首次日志/轨迹保留为 `_attempt1`，正式 JSON 使用成功写出的第二次结果。几何高度统计曾只选叶节点 CollisionAPI，漏掉父级 mesh merge，已在只读后处理中按实际层级补齐，并修正后续脚本筛选。

两次完整日志都没有 PhysX Error/Fatal、invalid transform、contact solver/articulation error；有既有 Kit Documents 目录创建 Error，单独记录在 JSON，不与动力学失败混淆。测试均无 NaN/Inf，进程均已退出。

**结论：暂不正式采用 merged USD 作为静态验收通过的 v0.2 simulation asset，也不进入 beta 控制实现。** merged 仍是质量/层级正确的候选，应先在下一轮确认 primitive cooked shapes/碰撞 schema，修复支撑接触后按同条件重跑 C1；不能把本次 C2 翻倒单独归因于 actuator hold。用户要求的本轮工作到此停止。

### Collision schema audit 与最小修复实验：300-step smoke 通过（2026-09-23）

本节取代上一节“primitive 未被正确 cooking 仍待确认”的状态：本机 A/B 落地实验已证实当前 MeshMerge-only primitive 不形成有效地面支撑。仍未运行修复后的完整 1500-step C1/C2，也未正式切换默认 asset。

**实际 schema 审计**（`generated/collision_schema_audit_v02_merged.json`）：以此前已验证的 geometry correspondence + Cube/Cylinder 类型定位五个支撑 prim，不把路径或 collection membership 当作有效 collider 的证据。公共前缀 `/car_with_xarm/base_footprint/collisions`：

| 支撑几何 | 实际后缀 | 原 GetAppliedSchemas() |
| --- | --- | --- |
| base_link 主体 | mesh_0/box | [] |
| back_left | mesh_1/cylinder | [] |
| back_right | mesh_2/cylinder | [] |
| front_left | mesh_3/cylinder | [] |
| front_right | mesh_4/cylinder | [] |

五项原 CollisionAPI=False、MeshCollisionAPI=False、PhysxCollisionAPI=False，collisionEnabled 未定义，直接 parent（mesh_0..4）schemas 也为 []。上层 collision Xform schemas 为 `[PhysicsCollisionAPI, PhysicsMeshCollisionAPI, PhysxMeshMergeCollisionAPI, CollectionAPI:collisionmeshes]`，collisionEnabled=True、approximation=convexHull。该 collision 容器原为 instance，子几何为 instance proxies。

`collection:collisionmeshes:includes` 指向上述 collision 根，expansionRule=expandPrims，原 excludes=[]。遍历 **包含 instance proxies** 并用 membership query 判定后，共解析出 **17 个 prim**：9 个 Xform 和 8 个几何叶节点。叶节点包括五个支撑 primitive、IMU 的 mesh_5/box、mid360/mesh、link_base/mesh。默认 collection 枚举不遍历 instance proxies 时只会列出根节点，不能以该不完整枚举断言 primitive 不在 collection。

对照的 xarm_link1 与 xarm_link6 collision mesh 叶节点自身也没有 CollisionAPI/MeshCollisionAPI/approximation（仅有 MaterialBindingAPI）；其 collision 父级具有相同的 MeshMerge schemas、convexHull 设置，通过实际 Mesh 成员形成合并 mesh collider。关键区别是 **collection 成员类型为 Mesh 还是 Cube/Cylinder**，不是所有叶节点都必须具备相同 schema。

**独立 A/B 诊断**（`scripts/diagnose_primitive_collision.py`）：CPU、dt=1/120、120 步，从相同 z=0.3 m 释放 1 kg 动态刚体，各组横向分开以免相互接触。分别测试 Cube 和横置 Cylinder。A 仅在 parent 使用 CollisionAPI + MeshCollisionAPI(convexHull) + PhysxMeshMergeCollisionAPI；B 直接在 primitive 上应用 CollisionAPI。没有改动机器人资产。

| 对照 | 最终刚体中心 z (m) | 穿地 |
| --- | ---: | --- |
| Cube A：MeshMerge-only | -4.811415 | 是 |
| Cube B：直接 CollisionAPI | 0.049999960 | 否 |
| Cylinder A：MeshMerge-only | -4.811415 | 是 |
| Cylinder B：直接 CollisionAPI | 0.075303882 | 否 |

两种直接 collider 的落地高度分别对应 Cube 半高 0.05 m、Cylinder 半径 0.0753 m。完整 runtime pose 见 `generated/primitive_collision_diagnostic_v02.json`。这验证了本机 Isaac Sim 4.5 对当前 schema 的行为，而不是根据名字猜测 cooking 结果。

**明确 postprocess 步骤**：`scripts/collision_schema_tools.py` 中的 `postprocess_merged_primitive_colliders()`，由 importer 的 `--postprocess-only` 调用；修复没有藏在静态测试脚本中。

```bash
# 原 merged 输出保持不变；本命令从它创建新 variant，不重新导入。
python scripts/import_usd.py --v02 --merge-fixed --postprocess-only
# 仅做 300-step C1 smoke。
python scripts/check_static_stability.py --mode C1 --collisionfix --steps 300 --headless
```

新增 `assets/mobile_manipulator_v02_collisionfix.usd` 是引用原 merged USD 的相对 sublayer override，迁移时需一起保留依赖层。拒绝覆盖已有 collisionfix。为能对 instance 子 prim author，仅在新 layer 将底盘 collision 容器 `instanceable=False`；visual 实例化不变。随后先从 MeshMerge collection **明确排除这五个支撑几何**，再对其添加 PhysicsCollisionAPI、collisionEnabled=True。复核五项均不再是任何 MeshMerge collection 成员，避免重复 collider；其余 mesh members 不变。没有将 primitive 转成三角网格，也未加隐藏支撑。

“**Isaac Sim 4.5 merge-fixed import 对本项目 primitive collision 需要显式 PhysicsCollisionAPI post-process。**”这里只处理主底盘 Cube 与四轮 Cylinder；不处理 IMU 的额外 Cube，不改变 xArm/gripper/camera/Livox mesh collision。

结构复核：13 rigid bodies、12 movable joints、17 个关键 frames、24 visual / 22 collision 几何均保留，frame 和世界坐标几何比较通过。所有原有 attribute 值保持不变，仅新增五项 collision schema/enable 属性、collection excludes 和必要的容器 instanceable override。原 URDF/USD 共 17 个文件的 SHA-256 与实验前一致（`generated/pre_collisionfix_hashes.json`），没有修改质量、惯量、COM、drive、wheel joint、merge-fixed 设置或 ROS 工程。runtime mass **28.500002097338 kg**，与 28.5 kg 差 **+0.000002097338 kg**。

**300-step smoke 结果**：保持 C1 初始 q targets，原 drive 参数不变；CPU、headless、dt=1/120、共 2.5 s。spawn z=0.03 m，下面初始 z 是 reset 后采样值。

| 指标 | 结果 |
| --- | ---: |
| initial root z | 0.027956218 m |
| minimum root z | -0.000263169 m |
| final root z | -0.000261903 m |
| first wheel-ground CONTACT_FOUND | **第 4 步**，四轮均有与 Ground/collisionPlane 的报告 |
| max abs roll | 0.003230754° |
| max abs pitch | 0.075676483° |
| 最低轮底几何 z | -0.000009691 m（约 0.01 mm，远小于 20 mm 失败阈值） |
| 最后 1 s root z change / range | 0 / 0 m |
| tipped / 持续下降 / 明显穿地 | 否 / 否 / 否 |
| NaN/Inf / PhysX Error/Fatal | 无 / 未发现 |
| arm 最大偏差 | 1.160585°（joint5，hold gate 通过） |
| 本次 smoke | **PASS** |

root 稳定于略负值符合轮心高度 0.075564 m 与半径 0.0753 m 的差：预期平地几何 root z≈-0.000264 m，无需调 COM/质量或强制为零。

首次 smoke 未采到 contact 回调，检查本机 Lab 源码发现默认 `/physics/disableContactProcessing=True`。仅在测试进程内临时设为 False，退出前恢复，并对 root 应用内存中的 PhysxContactReportAPI。重复同样 300 步补齐报告；两次 root/姿态轨迹一致。四轮第 4 步 CONTACT_FOUND 是接触生成事件，可能在 contact offset 范围内发生，不等同于几何最低点恰好触及 z=0 的时刻。旧记录以 `_without_contact_reports` 后缀保留。没有修改系统设置或持久配置。

短于 600 步的 smoke 使用最后 **1 s** 检查 settling，不把初始约 28 mm 的正常下落误算为持续弹跳；JSON 中沿用的 last_5s 字段由 `settling_evaluation_window_s=1` 和 window_note 明确标记。完整 1500 步仍使用最后 5 s。

最终报告：`generated/static_C1_v02_collisionfix.json`、对应 `_trajectory.npz`、`static_C1_v02_collisionfix_300.log`；schema 修复后审计为 `collision_schema_audit_v02_collisionfix.json`，结构验证为 `collisionfix_structure_validation_v02.json`，postprocess 改动清单为 `collisionfix_postprocess_v02.json`。完整日志分类见 `collisionfix_log_validation_v02.json`：无 PhysX Error/Fatal，仅既有 Kit Documents 目录类错误。

**当前结论：primitive 支撑问题的诊断与最小修复实验成功。** 原 merged 资产保留作失败对照；collisionfix 作为后续完整 C1 验证候选。本轮按要求停止，未执行修复后的 1500 步 C1、C2 或任何 vx/vy/wz 实现。


### v0.2-alpha 正式静态验收：C1 PASS，C2 支撑 PASS（2026-09-23）

以 `mobile_manipulator_v02_collisionfix.usd` 完成正式 C1 1500 步；确认 C1 通过后，才运行同条件 C2 1500 步。CPU physics、performance/headless、dt=1/120 s、每次 12.5 s，spawn placement=(0,0,0.03)。两次运行与 300-step smoke 相同的 GroundPlane 和初始状态。没有修改 URDF mass/inertia/COM、collisionfix 逻辑、wheel joints、原 USD drives 或 ROS 工程。所有实验前 assets/URDF 的哈希复核一致。

C1 保留 acceleration drives，targets 取 reset 后实际 q；C2 仅在内存中将六个 arm joints 的 stiffness/damping/maxForce 置零，gripper drives 不变。姿态保持仍是 test-only arm pose hold，并非正式执行器控制调参。

| 指标 | C1 | C2 |
| --- | --- | --- |
| steps | 1500 | 1500 |
| initial root xyz (m) | (-5.58793545e-09, -1.74622983e-10, 0.0279562175) | (-5.58793545e-09, -1.74622983e-10, 0.0279562175) |
| final root xyz (m) | (-3.94321978e-06, -7.87578756e-06, -0.000261902809) | (-5.68907708e-05, 5.17437002e-06, -0.00026165694) |
| initial RPY (deg) | (0, 0, 0) | (0, 0, 0) |
| final RPY (deg) | (4.62195626e-06, 0.000143814307, -0.00299855345) | (4.2715883e-07, -1.71938626e-05, -0.0018124983) |
| max abs roll (deg) | 0.00323075362 | 0.00328368722 |
| max abs pitch (deg) | 0.0756764829 | 0.625338617 |
| max root z deviation (m) | 0.0282193869 | 0.0282216147 |
| last 5s xy drift (m) | 0 | 0 |
| last 5s rotation (deg) | 0 | 0 |
| last 5s z range (m) | 0 | 0 |
| minimum wheel bottom z (m) | -9.69074952e-06 | -1.02073079e-05 |
| first wheel-ground CONTACT_FOUND step | 4 | 4 |
| tipped / sustained translation / sustained rotation | 否 / 否 / 否 | 否 / 否 / 否 |
| persistent bouncing / flying | 否 / 否 | 否 / 否 |
| 明显轮底穿地 / NaN/Inf | 否 / 否 | 否 / 否 |
| PhysX Error/Fatal | 未发现 | 未发现 |
| 验收 | **PASS：姿态保持下整车静态稳定** | **PASS：底盘支撑/数值稳定；机械臂无保持下垂** |

root 最终 z≈-0.000262 m 与轮心高度和半径决定的理论 -0.000264 m 一致，不是失败。两组最低轮底几何仅约 -0.01 mm，属于允许的接触 settling。

六个关节初始位置均约 0（实读最大绝对值 <5e-11 rad），精确值见 JSON；下表为相对初始值的角度变化：

| joint | C1 final Δ° | C1 max deviation° | C2 final Δ° | C2 max deviation° |
| --- | ---: | ---: | ---: | ---: |
| xarm_joint1 | -0.000738 | 0.093333 | 0.392084 | 1.308512 |
| xarm_joint2 | 0.141584 | 0.856742 | 65.109762 | 65.171869 |
| xarm_joint3 | 0.042389 | 0.442140 | -60.675077 | 60.941837 |
| xarm_joint4 | -0.004509 | 0.135352 | 0.308067 | 3.084721 |
| xarm_joint5 | 0.154381 | 1.160585 | 105.988512 | 106.854300 |
| xarm_joint6 | 0.000555 | 0.026359 | 0.491628 | 1.722353 |

C1 最大偏差为 joint5 的 **1.160585°**，六关节全部低于 5°，没有接近阈值的关节。早期未修复支撑时 joint6 的 6.2° 失败不能沿用到本次；当前 joint6 最大偏差仅 0.026359°。

**前 300 步与后 1200 步：** C1 前段完成约 28.2 mm 的正常下落 settling，xy 最远偏离初始位置约 0.0253 mm；从第 300 步到 1500 步，root xy excursion、z range、RPY 增量均为 0（tensor 记录精度内）。C2 前段机械臂被动运动及落地，底盘最大 pitch≈0.625339°；后段 root 同样无继续变化。因此没有“前期站住、后期缓慢漂移/倾斜”。这包含 PhysX settling/sleep，不是所有姿态、任意扰动下的稳定性证明。

**C2 机械臂行为：** joint2 在第 9 步首次超过 1°；joint3/4/5/6/1 分别在 32/46/47/57/58 步超过 1°。joint5 最大偏差 106.854300°。EEF 世界 z 从 0.261956 m 降至 0.075107 m；相对 root 的 z 从 0.234000 m 降至 0.075368 m，确认有明显关节构型下垂，并非只有整车正常落地。第 20 步接触报告首次记录夹爪 right_finger 与 ground 的 CONTACT_FOUND，后续还有 link5/link6/夹爪接触；CONTACT_FOUND 可在 contact offset 范围内产生，不等同于精确几何零间隙。C1 未记录 arm-ground 接触。两次均有四轮与地面接触，底盘没有因 C2 下垂失去稳定支撑。

C2 的 PASS 只指底盘支撑及数值稳定，不表示机械臂保持 target。无 actuator hold 的机械臂不能代表真实上电使能状态，正式 xArm position control 属于 v0.2-beta。

**日志：** 两组均无 PhysX Error/Fatal、invalid transform、solver/articulation error、NaN/Inf。有接触材质查询 Warning：`PxShape::getMaterialFromInternalFaceIndex received 0xFFFFffff as input - returning NULL`，C1 1133 次、C2 2263 次，完整保留并记录到 JSON。这不是 Error/Fatal，也未伴随本次姿态发散；其具体原因未在本轮修复，不能写成“无任何 PhysX warning”。另有既有 Kit Documents 目录 Error，单独分类。

**正式 pipeline 与使用：** 同一个 `mobile_manipulator_v02_isaac.urdf` → `import_usd.py --v02 --merge-fixed` → `import_usd.py --v02 --merge-fixed --postprocess-only` → `mobile_manipulator_v02_collisionfix.usd`。保留 collisionfix 文件名作为正式 simulation asset，无需再复制/分叉 URDF 或资产；原 merged USD 是其只读依赖和导入对照。postprocess 仍要求已有 A/B 诊断证据 JSON，缺失时先运行 `diagnose_primitive_collision.py --headless`；已有输出的保护行为不变，不能直接覆盖。迁移需带上 assets 依赖层。

查看正式模型可用 `python scripts/load_mobile_manipulator.py --v02-sim`；默认不带参数仍保留 v0.1 结构查看入口。此次只检查新选择参数的语法和资产路径，未额外启动 GUI。正式验收命令：

```bash
python scripts/check_static_stability.py --mode C1 --collisionfix --steps 1500 --headless
# C1 PASS 后再运行：
python scripts/check_static_stability.py --mode C2 --collisionfix --steps 1500 --headless
```

**碰撞范围限制：** Isaac Sim 4.5 当前导入路径下，primitive geometry 经 PhysxMeshMergeCollisionAPI 未验证为有效 direct collider；v0.2 仅对任务关键的 chassis/wheel support primitives 显式 author PhysicsCollisionAPI。IMU Cube 未扩大修复；将来需要 sensor housing collision 时单独处理。本次没有加入传感器仿真、自碰撞、悬挂或真实麦轮滚子。

报告为 `generated/static_C1_v02_collisionfix.json`、`static_C2_v02_collisionfix.json`，对应 `_trajectory.npz`，日志为 `static_C1_v02_collisionfix_1500.log` / `static_C2_v02_collisionfix_1500.log`；正式结论见 `generated/v02_alpha_acceptance.json`。300-step 报告/轨迹已以 `_300step` 后缀保留。

**结论：v0.2 merged + primitive collision postprocess model 在机械臂姿态保持条件下，正式通过基础静态稳定性验证。** 当前具备进入 v0.2-beta 的基础，可开展 xArm 正式 position control 和 planar base vx/vy/wz control，但这些功能尚未实现。本轮到此停止。

### v0.2-beta1：Isaac Lab 配置与 xArm6 position control（2026-09-24）

已在 `control-v0.2-beta` 分支新增 `mobile_manipulator/assets/mobile_manipulator_cfg.py`，导出 `MOBILE_MANIPULATOR_CFG`；标准控制入口为 `scripts/test_arm_position_control.py`。沿用已验收 collisionfix USD、floating base 和原 acceleration drives，通过 `ImplicitActuatorCfg` 的 `None` 继承实际运行参数。没有修改 alpha 资产、URDF、质量、惯量或碰撞。

**600 步 hold、单关节正反向、六关节组合及回零均 PASS**，各段 5 s / 120 Hz。运行时仍为 28.500002097 kg、13 bodies、12 joints；stiffness/damping/effort 与 alpha 相同。最大稳态平均误差 0.1928°；最大短时超调 3.2793°（回零 joint3），随后收敛。落地后四轮保持接触，无 PhysX Error/Fatal、NaN/Inf、撞限位或持续漂移。既有接触材质 Warning 和 Kit 目录 Error 单独记录。

正式单关节基线用 joint1 ±0.15 rad：joint2 的先行实验触发了短时夹爪-ground 接触，记录已保留，未以此调驱动或模型。接口为六维**绝对关节角 rad** → `Articulation.set_joint_position_target()` → `write_data_to_sim()`，夹爪仅审计，未开发 vx/vy/wz。

通俗说明、运行命令、源码依据、夹爪限制和完整指标见 [BETA1_CONTROL.md](BETA1_CONTROL.md)；机器可读结论为 `generated/beta1_acceptance.json`。alpha tag 与导入/碰撞修复 pipeline 均保留。

### v0.2-beta2：Planar Base Control（2026-09-24，验收未通过）

新增 `mobile_manipulator/control/planar_base.py`，通过 Isaac Lab 的 `quat_apply_yaw()` 转换 body-frame `[vx,vy,wz]`，只替换 root COM 世界速度的 vx/vy/wz，保留 PhysX 的 vz/wx/wy。提供可配置仿真安全限幅；没有加入真机 gain、lag、deadzone，也没有修改 alpha/beta1 资产或 xArm 参数。

零指令、±x、±y、90° **初始朝向**下的 body +x、组合运动与软件 clamp 已验证；但纯 ±0.4 rad/s yaw 指令在物理步前正确写入后，几乎被求解过程抵消，2 s 仅旋转约 +0.037°/-0.029°，因此 **beta2 总验收 FAIL**。没有通过改摩擦或速度补偿处理失败。90° 坐标测试不代表已成功执行转向。

支撑和 xArm hold 基本稳定，无 PhysX Error/Fatal 或 NaN；已知接触材质 Warning 单独保留。结果、边界与后续待查项见 [BETA2_BASE_CONTROL.md](BETA2_BASE_CONTROL.md)，机器可读总表为 `generated/beta2_acceptance.json`。当前定位为 nominal ideal **写入目标**接口，实际求解后速度不保证等于目标；建议先解决原地 yaw 响应再宣告 beta2 完成。本轮未开始 G2。

### beta2-contact diagnostic（2026-09-24，仅实验候选）

运行时确认 `Ground/geom` 与 `Ground/collisionPlane` 为两个独立重叠 collider。诊断场景禁用 geom 后，原摩擦下 pure yaw 仍接近零；同一单地面下，仅把四轮**有效接触对摩擦**改为 0，实际 wz 恢复至约 ±0.39985 rad/s，±x/±y 也恢复至约 ±0.2 m/s，法向支撑、arm hold 均正常。有效摩擦 0.05 也能转，但 yaw 仍衰减约 11%。

推荐下一轮采用“单地面 + scene runtime 的 wheel-only 有效零切向摩擦”候选，不把材质逻辑藏进 controller。当前 formal asset、controller、质量和 xArm 参数均未改动；beta2 正式验收状态尚未晋升。证据、有效摩擦合成方式、冲量和 strong-inference 边界见 [BETA2_CONTACT_DIAGNOSTIC.md](BETA2_CONTACT_DIAGNOSTIC.md)，总表为 `generated/beta2_contact/contact_diagnostic_summary.json`。未开始 G2。

### beta2-contact diagnostic 收尾记录（2026-09-24）

pure yaw failure 表现为：±0.4 rad/s 指令在 physics step 前正确写入，求解后 wz 却接近零。USD schema、PhysX actor/shape 与独立接触冲量共同确认 `Ground/geom` 和 `Ground/collisionPlane` 是两个独立重叠 collider；仅消除重复 ground，仍不能恢复 pure yaw。

四轮材质 A/B 实验确认 **fixed-cylinder wheel tangential friction 是 pure yaw failure 的主要原因**。单 ground + wheel effective friction=0 时，±0.4 rad/s 的实际平均 yaw 速度约为 +0.39985/-0.39985 rad/s，基本精确恢复；±x/±y 约为 ±0.2 m/s，z/roll/pitch 支撑、四轮 contact 和 xArm hold 均正常，无 PhysX Error/Fatal 或 NaN/Inf。low effective friction=0.05 时仍有约 11% yaw 速度损失。

当前正式推荐方案为：**单一 ground collider；四轮负责 normal support，wheel effective tangential friction=0；planar controller 负责 x/y/yaw。** 后续应通过 scene/runtime configuration 显式启用，不改通用 collisionfix 资产或 controller 算法。这里的零摩擦指最终 wheel-ground 接触对的有效值；诊断通过 wheel-only 材质及 `min` combine mode 实现，ground 材质保持不变。该方案属于仿真抽象，不是实车摩擦标定结果。

**本轮未正式应用该配置到 beta2 final setup，beta2 总验收仍未更新为 PASS。** `BETA2_BASE_CONTROL.md`、`BETA2_CONTACT_DIAGNOSTIC.md`、`generated/beta2_acceptance.json` 和 `generated/beta2_contact/contact_diagnostic_summary.json` 均已保存；保留原始失败结果及全部诊断数据。本次收尾只追加 README 日志，未继续修改 controller、scene、asset 或测试逻辑，未开始 beta3/G2、camera、RL 或真实底盘参数标定。


### formal beta2 contact abstraction + regression（2026-09-24，v0.2-beta2 PASS）

正式采用 **Nominal holonomic planar base model**：body-frame `[vx,vy,wz]`（m/s、m/s、rad/s）→ 不变的PlanarBaseController → floating root planar motion。新增独立 `mobile_manipulator/scene/planar_support.py` scene/runtime配置，保留Ground视觉Mesh但关闭其collision，只让一个native Plane参与物理接触。重复碰撞来自本机GroundPlane构造时给`/geom`追加的`collision=True`包装；没有修改SDK或冻结robot asset。

四个fixed-cylinder wheel support colliders绑定专用zero static/dynamic friction、`min` combine材质；ground仍为0.5/average，runtime有效pair friction确认为0，切向冲量为0。四轮继续承担normal/gravity support、z、roll/pitch和接触几何，不承担真实麦轮planar traction。**friction=0是simulation abstraction，不是实车摩擦模型或摩擦系数估计**。未来x/y response difference、lateral efficiency、deadzone、acceleration、lag、delay、noise、wheel asymmetry、cross coupling属于real-base identification + sim-to-real response model，在command→base response层建模，不用fixed-cylinder friction替代。

完整回归由 `scripts/run_beta2_regression.py` 串行启动10个独立simulation进程；zero、±x、±y、pure ±yaw、实际转到约90°后的body +x、combined和configurable clamp全部PASS，所有落地/停止段及日志复核通过。±x/±y平均实际≈±0.2 m/s；pure ±yaw平均实际为+0.399853/−0.399848 rad/s，2 s yaw为+0.799297/−0.800132 rad。90°测试由yaw指令达到89.834°后，body +x得到world Δy=0.396783 m、Δx=0.002088 m。combined实际≈[0.150230,0.099698,0.249912]；clamp只验证软件，不测试真车最大速度。

每项runtime确认physical ground collider count=1、四轮effective static/dynamic friction=0、落地后接触覆盖率100%，法向冲量约2.32988 N·s/step。最大roll/pitch为0.000456°/0.005910°；全程最大z变化30.272 mm（落地），运动阶段最大0.000238 mm。zero末1 s仍有1.66 mm的root xy位移，符合既有稳定性门限，未宣称严格位置保持。vz/wx/wy继续由PhysX自由响应，逐步保留差为0；xArm最大joint deviation=1.182977°。无NaN/Inf、倾覆、PhysX Error/Fatal、PhysX warning或持续solver instability；既有Kit目录Error单独记录。18个冻结文件SHA-256前后一致，controller、USD、URDF、mass/inertia、wheel fixed joints和beta1 actuator参数均未修改。

历史链保留：**第一次beta2 pure yaw FAIL → contact diagnostic确定原因 → formal contact abstraction applied → full regression PASS**。详见 [BETA2_BASE_CONTROL.md](BETA2_BASE_CONTROL.md)；`generated/beta2_acceptance.json`最终`pass_test=true`，详细日志/轨迹位于`generated/beta2_formal/`，轨迹继续Git ignore。**可以正式认为v0.2-beta2 PASS并准备同名tag；本轮未创建tag。** 未开始G2 beta3、camera、ROS2、scene task、RL或实车标定。

### GUI visualization demo added（2026-09-24）

新增 `scripts/demo_mobile_manipulator_gui.py`，仅用于GUI人工观察和manual smoke；不是新的正式控制阶段，不写beta1/beta2 acceptance。demo复用 `MOBILE_MANIPULATOR_CFG`、beta1 reset后的xArm absolute joint-position hold、正式 `PlanarBaseController` 及 `configure_planar_support()` / `audit_planar_support()`。地面仍由原GroundPlane创建，碰撞启用/轮材质全部交由冻结的正式planar support helper配置；没有另写一套ground/friction override。无G2控制、ROS2或sensor实例。

键盘辅助代码为 `scripts/demo_keyboard.py`；可选GUI事件注入smoke为 `scripts/demo_gui_smoke.py`。本机API依据为Lab `devices/keyboard/se2_keyboard.py`、Kit `omni.kit.ui_test/input.py`、安装版本的 `carb/input.pyi` 和 `omni.appwindow/_appwindow.pyi`。使用 `carb.input` keyboard subscription、KEY_PRESS/KEY_RELEASE及SHIFT modifier；COMMA/PERIOD+Shift分别对应用户习惯中的`<`/`>`，不假设收到大写字符事件。

#### How to run GUI demo

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python scripts/demo_mobile_manipulator_gui.py
```

同一环境的直接路径（无需激活）：

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
/home/xiangchen/miniconda3/envs/env_isaaclab/bin/python scripts/demo_mobile_manipulator_gui.py
```

要求桌面会话可用、`HEADLESS=0`和`LIVESTREAM=0`（未设置时默认为0）；不要加`--headless`。AppLauncher以GUI、CPU physics、performance rendering、单GPU启动，physics dt保持1/120 s。自动设置斜后方俯视第三人称viewport，可用鼠标调整；没有新增camera sensor。落地2 s仿真时间并确认四轮支撑后打印`DEMO_READY`，即可操作。

**key-state mode：** 点击GUI viewport取得焦点，按住运动键持续运动，松开该键停止。先按住Shift再按movement key；本次按键的holonomic映射保持到movement key释放，先松Shift不会意外转成yaw。多键时最新movement key生效，松开它停止，不恢复较早的键。k/K/SPACE、reset、窗口焦点变化或暂停均清除运动状态，按键自动repeat不会重新启动；要重新松开再按。ESC交给Kit；关闭窗口或Ctrl+C退出。不要边驾驶边在属性/文本框输入。

下表L=`linear_speed`、W=`yaw_speed`，向量为**body-frame [vx,vy,wz]**：

| 按键 | 指令/行为 |
| --- | --- |
| i / , | `[+L,0,0]` / `[-L,0,0]` |
| j / l | `[0,0,+W]` / `[0,0,-W]` |
| u / o | `[+L,0,+W]` / `[+L,0,-W]` |
| m / . | `[-L,0,-W]` / `[-L,0,+W]` |
| Shift+J / L | `[0,+L,0]` / `[0,-L,0]` |
| Shift+U / O | `[+L,+L,0]` / `[+L,-L,0]` |
| Shift+M / >（Shift+句号） | `[-L,+L,0]` / `[-L,-L,0]` |
| Shift+I / <（Shift+逗号） | `[+L,0,0]` / `[-L,0,0]` |
| k / K / SPACE | 清除按键状态并stop |
| q / z | L和W同时×1.1 / ×0.9 |
| w / x | 仅L×1.1 / ×0.9 |
| e / c | 仅W×1.1 / ×0.9 |
| R（r也可） | command=0；恢复初始root pose、零root速度、初始关节位置和arm hold；重新正常落地，不重启App |
| t / b | 忽略；不提供vz指令 |

初始L=**0.20 m/s**、W=**0.40 rad/s**。每次调速打印当前设置；默认2 Hz显示speed、body command、world实际vx/vy/wz和x/y/yaw。`--status-hz`支持2～5 Hz。reset保留速度设置。

默认demo安全范围：L在[0.02,0.50] m/s、W在[0.05,1.00] rad/s，可用 `--linear-speed-min/max`、`--yaw-speed-min/max` 配置，范围需包含初始速度。限幅只属于demo：平面x/y各自限幅，holonomic对角线不归一化（保持teleop键位语义），不代表真机极限或sim-to-real标定。所有运动仍经正式controller；只有显式reset执行一次性root/joint状态恢复，正常循环不写pose，vz/wx/wy不锁死。

建议依次观察前后、pure yaw、前后+yaw、Shift横移/四个对角线、stop、调速、reset；最后用j/l转约90°再按i，确认i始终是车体前向。xArm始终hold，无机械臂或夹爪teleop。

可选自动GUI smoke（仍创建真实GUI并render，经Carb input provider注入press/release/Shift事件；不是正式regression）：

```bash
python scripts/demo_mobile_manipulator_gui.py --smoke > generated/gui_demo_smoke.log 2>&1
```

独立输出 `generated/gui_demo_smoke.json`、`gui_demo_smoke.log` 和 `gui_demo_initial.png`；不更新任何正式acceptance。低GUI吞吐需与physics correctness分别判断，不为FPS改physics/controller参数。

本轮真实GUI自动smoke已通过，正常退出码0：2756个physics/render steps、311个已接收键盘事件，覆盖8个普通movement、8个Shift movement、转90°和随后body forward，以及调速六键/上下限、松键/k/K/SPACE stop、运动中reset及reset后恢复控制。90°测试起始yaw=89.84675°，body +x产生world Δxy=[0.001997,0.396784] m。截图确认底盘、四轮与xArm完整可见。runtime只有Plane参与地面接触，physical ground=1，四轮effective friction=0；四轮motion samples均保持normal contact。xArm最大偏差1.182977°，最大roll/pitch=0.000456°/0.005910°；vz/wx/wy保留误差=0，落地有非零自由响应。无NaN/Inf、PhysX Error/Fatal、PhysX warning或观察到的持续solver instability。

GUI日志包含4条既有Kit Documents/screenshots/shared目录Error，以及TLAS容量提示、Hydra prim尚未populated与menu delegate Warning；已与`generated/lab_gui_lowmem.log`、`generated/exit_check_gui.log`对照，属此前GUI也出现的非阻塞类型，实际viewport截图成功。smoke阶段墙钟约101.82 s、平均约27.07个physics+render steps/s（含额外输入/截图render开销，不等同纯viewport FPS）；没有因此调整physics dt、solver、contact或controller。本次覆盖范围内未发现GUI相对headless beta2的控制行为差异。

本轮仅README和三个demo相关Python文件为Git变更；43个原有源码/资产/URDF/验收文件SHA-256前后一致，beta1/beta2 PASS JSON原字节保持不变，`git diff --check`通过。GUI smoke只作独立观察记录，不改变beta2验收结论；到此停止。
