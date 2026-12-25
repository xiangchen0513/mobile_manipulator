# 项目操作命令

## 基础设施配置与纯 CPU 示例

[总配置](mobile_manipulator/config/infrastructure.yaml) · [配置接入指南](docs/guides/infrastructure.md) · [公共源码架构与开发指南](docs/guides/source_architecture.md)

```bash
# 查看配置组合、来源溯源、主配置与 profile 差异、场景工作区绑定及纯 CPU 体检（零 GPU、零仿真，任意工作目录可用）
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B -m mobile_manipulator.modules profiles
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B -m mobile_manipulator.modules profile --profile cpu_baseline --provenance
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B -m mobile_manipulator.modules profile --scene open_table_50 --summary
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B -m mobile_manipulator.modules profile --scene constrained_shelf_35 --summary
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B -m mobile_manipulator.modules doctor --profile cpu_baseline --summary
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B -m mobile_manipulator.modules doctor --profile gpu_research --summary
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B -m mobile_manipulator.modules profile --set segmentation=yolo26_coco_seg --set mapping=curobo_v2_mapper --summary

# 纯 CPU 示例（无 Isaac Sim / 无 GPU / 明确标注 collision_checked=False 与非物理执行）
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/demo_infrastructure.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/example_01_inspect_infrastructure.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/example_02_cpu_grasp_and_ik.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/example_03_config_backend_switching.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/example_04_high_level_policy_skeleton.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/example_05_config_swap_and_scene_workspace.py
```

## Isaac Sim 与控制入口

> 当前双 RTX 3070 Ti 的驱动/NVML 已恢复一致；用户已确认 empty、50 cm RGB-D、Mission02 正常。自动验收与退出状态见 [本轮运行验收](docs/archive_legacy_codex/version_log/FOUNDATION_PRE_RL_RUNTIME_VALIDATION.md)，历史冻结记录不改写。

本文件列用户直接操作的 `launch/` 入口，另按本轮要求列出独立 Isaac 排障工具；其他开发验收仍见开发文档。先启动并保持一个 GUI 实例运行，再从另一终端发送命令。控制入口只在 `launch/control/`：


当前默认夹爪是 `mobile_manipulator/config/values/gripper.yaml` 的 `selection.type: parallel`；`gripper_cfg.py` 负责读取，不增加 GUI 夹爪参数。修改后重启；legacy_g1 仅保留为旧方案。参数入口见 [PROJECT_CONFIGURATION.md](docs/archive_legacy_codex/design/PROJECT_CONFIGURATION.md)。

物理设备 `--device` 与渲染设备 `--render-gpu` 独立：双 3070 Ti 使用 `cuda:1` / `1`；CPU Physics 调试可用 `cpu` / `1`。单 RTX 2060 使用 `cpu` / `0`（本轮未在笔记本重验）；双 RTX 3090 按 AGENTS 核对后用 `cuda:0` / `0`（本轮未验）。本轮 CUDA_VISIBLE_DEVICES 未设置，不能静默重映射索引。

不指定 render-gpu 时保留 AppLauncher/Kit 选择；推荐显式指定。已有 `--kit_args="--/renderer/multiGpu/enabled=false --/renderer/activeGpu=1"` 仍兼容。若同时传 render-gpu，两者必须一致。工具输出 LAUNCH_REQUEST 与 LAUNCH_RUNTIME，用后者核对实际值。

### 独立环境诊断（每次只运行一条，等待自动退出）

```bash
conda activate env_isaaclab
cd ~/isaac/projects/mobile_manipulator
python tools/diagnostics/check_isaac_runtime.py --device cuda:1 --render-gpu 1
python tools/diagnostics/check_isaac_runtime.py --device cpu --render-gpu 1
python tools/diagnostics/check_isaac_runtime.py --headless --device cuda:1 --render-gpu 1
```

默认 120 步，验证动态方块落地、写报告并关闭；不是机器人/相机/抓取验收。报告默认位于 `generated/evidence/isaac_runtime/`，自定义 `--run-dir PATH`；完整日志重定向和外部时限见 [排查指南](docs/reference/ISAAC_GPU_RUNTIME_GUIDE.md)。不要在已有 GUI 后台仍运行时执行。

### 服务器 CPU Physics 与单 GPU 示例

```bash
# 双 3070 Ti，CPU Physics + 显示卡 1 渲染
python launch/mobile_manipulator_gui.py --device cpu --render-gpu 1 --scene empty
# 单 RTX 2060，本轮未在该设备重验；先检查设备再使用
python launch/mobile_manipulator_gui.py --device cpu --render-gpu 0 --scene empty
```

## Terminal 1：先启动 GUI，并保持运行。

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
```

### 默认空场景（调试安全默认）
```bash
python launch/mobile_manipulator_gui.py --device cuda:1 --render-gpu 1 --scene empty
```

### 正式研究场景一：50 cm 开放桌面（`open_table_50`）
```bash
python launch/mobile_manipulator_gui.py --device cuda:1 --render-gpu 1 --scene open_table_50 --base-safety-mode task --camera-profile real_intrinsics --camera-preview --kit_args="--/renderer/multiGpu/enabled=false"
python launch/mobile_manipulator_gui.py --device cpu --render-gpu 0 --scene open_table_50 --base-safety-mode manual_safe --camera-profile real_intrinsics --camera-preview
```

### 正式研究场景二：50 cm 操作层受限货架（`constrained_shelf_35`，35 cm 层间净空）
```bash
python launch/mobile_manipulator_gui.py --device cuda:1 --render-gpu 1 --scene constrained_shelf_35 --base-safety-mode task --camera-profile real_intrinsics --camera-preview --kit_args="--/renderer/multiGpu/enabled=false"
python launch/mobile_manipulator_gui.py --device cpu --render-gpu 0 --scene constrained_shelf_35 --base-safety-mode manual_safe --camera-profile real_intrinsics --camera-preview
```

正式研究场景已收敛为 `open_table_50` 与 `constrained_shelf_35`（两者操作支撑面均为 0.50 m、前沿均为 x=0.90 m，30 cm 净空及 `mixed`/`ycb`/`builtin` 资产包通过配置参数选择；`empty` 仅保留作默认空场调试）。此入口只加载场景，不自动执行观察或抓取。设备选择仍按实际硬件；笔记本可显式使用 `--device cpu`。

## 独立 RGB-D 观察演示（RL-1b，无键盘/Socket）

```bash
conda activate env_isaaclab
cd ~/isaac/projects/mobile_manipulator
python launch/experiments/active_view_preview.py --device cuda:1 --render-gpu 1 --kit_args="--/renderer/multiGpu/enabled=false"
```

双 RTX 3070 Ti 的以上组合已验证。程序加载 experiment1_table50/parallel，保持原位，保存 RGB、米制深度、相机外参和实际状态，验证原目标 Hold 与一次 Reset 后自动退出。输出位于 `generated/experiments/rl1_runtime/<时间戳>/`，详见 [运行核心说明](docs/archive_legacy_codex/design/RL1_RUNTIME_IMPLEMENTATION.md)。这不是目标观察、主动视点策略或抓取演示；不会启动 PPO。

启动前确认没有其他 Isaac 实例。单 GPU 笔记本按设备规则改为 `--device cpu --render-gpu 0`；该新入口本轮未在笔记本验证。不指定 `--out` 可避免覆盖已有实验目录。

## 主动观察与 RGB-D 感知实验（RL-2，当前 PARTIAL）

```bash
conda activate env_isaaclab
cd ~/isaac/projects/mobile_manipulator
python launch/experiments/active_view_rgbd.py --device cuda:1 --render-gpu 1 --kit_args="--/renderer/multiGpu/enabled=false"
```

这是独立科研入口，使用 experiment1_table50/parallel，计划固定底盘执行三个观察视点，不抓取、不训练。参数针对双 RTX 3070 Ti；其他设备按 AGENTS 选择，本入口尚未在其他设备验证。每次创建 `generated/experiments/rl2_active_view/<时间戳>/`，有限步数并自动退出，总运行预算不超过 600 秒；启动前确认无其他 Isaac 实例。

**当前不能作为成功演示使用**：2026-12-08 唯一一次运行在 Home→观察中间姿态的执行前筛查被拒绝，未执行观察运动。未放宽门槛，原配置预计仍会拒绝；应先处理初始路径问题，不盲目反复运行。具体原因、已有代码及实际证据见 [RL-2 实验记录](docs/archive_legacy_codex/design/RL2_ACTIVE_VIEW_RGBD.md)。历史 RL-1b 入口保持原用途。

## Terminal 2：人工发送控制指令

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python launch/control/send_arm_target.py --deg 2 -94 -2.6 -0.5 97.2 -2.3
python launch/control/send_arm_target.py --home
python launch/control/send_arm_target.py --observation
python launch/control/send_gripper_target.py 1.0  # open
python launch/control/send_gripper_target.py 0.5  # intermediate
python launch/control/send_gripper_target.py 0.0  # closed
python launch/control/send_runtime_command.py reset
python launch/control/send_runtime_command.py base --vx 0.05 --duration 2
python launch/control/send_runtime_command.py base --vx -0.05 --duration 2  # retreat
python launch/control/send_runtime_command.py base --vy 0.05 --duration 2
python launch/control/send_runtime_command.py base --wz 0.05 --duration 2
python launch/control/send_runtime_command.py stop
```

## 早期 M0 演示 Missions（已退役）

早期 M0 阶段的三个 40 cm 桌面演示脚本（`01_ground_truth_grasp`、`02_ground_truth_grasp_rgbd`、`03_occlusion_scene`）及对应 GUI 演示开关已在 `infra02` 中正式退役移除（详见 [launch/missions/README.md](launch/missions/README.md)）。历史原始报告与封存证据仍完整保留在 `docs/archive_legacy_codex/` 与 `generated/evidence/` 中。当前正式仿真调试请直接使用上方 `launch/mobile_manipulator_gui.py --scene open_table_50` 或 `--scene constrained_shelf_35`。


## 注：Terminal 1的启动参数说明

### `launch/mobile_manipulator_gui.py`：场景与 GUI

参数放在脚本路径后，可以组合使用。以下按日常 GUI 操作整理；开发诊断参数保留在对应开发文档中。

#### 常用参数

| 参数 | 默认值 | 用法与作用 |
| --- | --- | --- |
| `--render-gpu N` | 未指定 | 独立 RTX/Vulkan GPU 编号；与 Kit activeGpu 冲突时报错。 |
| `--scene NAME` | `empty` | 选择场景，选项见下表。 |
| `--base-safety-mode MODE` | `manual_safe` | 选择底盘安全策略，选项见下表。 |
| `--camera-profile NAME` | `sim_default` | 选择相机配置，选项见下表；非默认 profile 需要同时启用相机。 |
| `--camera-preview` | 关闭 | 不带值；启用 wrist Camera，并默认与右侧 Stage 共用标签；停靠失败保留浮动预览，保留主 Perspective viewport。 |
| `--enable_cameras` | 关闭 | 不带值；启用 RGB/Depth sensor，不主动打开预览窗口。已有 `--camera-preview` 时可省略。 |
| `--status-hz HZ` | `2` | 终端状态打印频率，允许 `2`～`5` Hz；例如 `--status-hz 3`。 |
| `--arm-cartesian-speed VALUE` | `0.10` m/s（当前配置默认值） | Numpad 末端平移合速度，有限正数；桌边低速探索可显式设为 `0.03`。 |
| `--arm-cartesian-angular-speed-deg-s VALUE` | `30` deg/s（当前配置默认值） | Numpad 旋转合角速度，有限正数；内部转换为 rad/s，与线速度独立。低速探索可显式设为 `10`。 |
| `--debug-input` | 关闭 | 不带值；打印键盘原始事件与解析结果。 |
| `--linear-speed-min VALUE` | `0.02` m/s | 键盘线速度调节的下限，需满足 `0 < VALUE <= 0.20`；不改变初始线速度 0.20 m/s。 |
| `--yaw-speed-min VALUE` | `0.05` rad/s | 键盘角速度调节的下限，需满足 `0 < VALUE <= 0.40`；不改变初始角速度 0.40 rad/s。 |
| `--rendering_mode MODE` | `performance` | Isaac Lab 渲染 preset：`performance`、`balanced`、`quality`、`xr`；当前已验证视觉基线使用 `performance`。 |
| `-h` / `--help` | — | 查看完整参数帮助。 |

`--device` 支持 `cpu`、`cuda`、`cuda:N`，默认 `cpu`，配置 physics / simulation tensors / DLS compute device。**CPU physics 不代表整个 Isaac Sim 不使用 GPU rendering**；GUI/RTX/Camera 仍使用 GPU。此入口不支持 headless 或 livestream。配置来源见 [CONFIGURATION.md](docs/archive_legacy_codex/design/CONFIGURATION.md)。

```bash
# 服务器或轻量 CUDA 验证：CUDA physics / tensors
python launch/mobile_manipulator_gui.py --scene constrained_shelf_35 --device cuda:1 --render-gpu 1 --kit_args="--/renderer/multiGpu/enabled=false"

# 当前笔记本日常开发推荐：CPU physics；RTX renderer 仍使用 GPU
python launch/mobile_manipulator_gui.py --device cpu --render-gpu 0 --scene open_table_50

# 当前笔记本 Camera / manual teleop 推荐：CPU physics + GPU RTX rendering
python launch/mobile_manipulator_gui.py --device cpu --render-gpu 0 --scene open_table_50 --camera-preview --camera-profile real_intrinsics
```

当前 RTX2060 6GB、约16GB RAM、无 Swap 的笔记本不推荐将 CUDA physics + GUI + Camera 作为日常交互工作流。已有轻量 CUDA 自动化通过不代表该组合在本机始终稳定；视觉异常/卡顿也不能直接判为 OOM。服务器 CUDA 路线保留，详见 [CONFIGURATION.md](docs/archive_legacy_codex/design/CONFIGURATION.md)。

#### `--scene`：公开场景选项（收敛为两类正式场景 + 空场默认）

| 选项 | 内容 |
| --- | --- |
| `empty` | 默认空场景（仅调试用），保留 robot 与 ground，避免默认意外建场。 |
| `open_table_50` | **正式研究场景一**：50 cm 开放桌面（宽 0.96 m、深 0.45 m、顶面高 0.50 m、前沿 x=0.90 m，5 块静态结构、默认 mixed 20 物体）。 |
| `constrained_shelf_35` | **正式研究场景二**：50 cm 操作层三层受限货架（宽 0.96 m、深 0.45 m、前沿 x=0.90 m、层间净空 0.35 m，37 块静态结构、默认 mixed 20 物体；30 cm 净空及 `mixed`/`ycb`/`builtin` 资产包通过配置参数切换）。 |

> 历史实验场景 ID（如 `exp04_*`、`exp03c_*`、`experiment1_table50`、`tabletop40*`、`occlusion40*` 等）仅保留于 `mobile_manipulator.scene.catalog.resolve_legacy_scene_cfg()` 供历史实验脚本或归档回读，不再作为公开 GUI `--scene` 选项。

#### `--base-safety-mode`：安全策略选项

| 选项 | 接触前 | 接触后 |
| --- | --- | --- |
| `manual_safe` | 人工驾驶默认。保守 geometry 净空小于 4 cm 时，限制平移与旋转合成的 surface speed 至 0.02 m/s。 | 允许首次真实 contact；随后过滤继续压入的命令，允许退离。 |
| `task` | 保留全局 Base Action limits，不做接触前距离限速。 | 同样记录 contact、过滤继续压入的命令、允许退离。 |
| `legacy` | 启用旧固定 table-front guard，保留历史限速行为；用于 debug／历史兼容。 | 保留 contact safety。 |

所选策略作用于同一 GUI 实例的键盘、Terminal 2 底盘命令和共用执行路径的代码控制。旧 guard 不代表正式桌边工作空间。

#### `--camera-profile`：相机配置选项

| 选项 | 用途 |
| --- | --- |
| `sim_default` | C1 regression baseline，默认配置。 |
| `real_intrinsics` | 推荐 task camera profile；配合 Terminal 2 的 `--observation` 使用已验证观察位姿。 |
| `real_extrinsics_candidate` | 真实外参候选，仅供诊断；mount 尚未通过任务视觉验收。 |

`--camera-profile` 只选择相机配置，不移动机械臂。普通 GUI 启动后，在 Terminal 2 执行 `send_arm_target.py --observation` 进入推荐观察位姿。相机配置细节见 [CAMERA_INFRASTRUCTURE.md](docs/archive_legacy_codex/design/CAMERA_INFRASTRUCTURE.md)。

组合示例：

```bash
# 50 cm 开放桌面 + 推荐相机 + 实时预览；安全策略默认 manual_safe
python launch/mobile_manipulator_gui.py --device cpu --render-gpu 0 --scene open_table_50 --camera-profile real_intrinsics --camera-preview

# 50 cm 受限货架 + task 策略 + 推荐相机 + 实时预览
python launch/mobile_manipulator_gui.py --device cpu --render-gpu 0 --scene constrained_shelf_35 --base-safety-mode task --camera-profile real_intrinsics --camera-preview
```

## 注：Terminal 2的启动参数说明

Terminal 1 的 GUI 必须已启动并保持运行。下面三个脚本向该实例发送命令；返回 `accepted` 表示命令已接收／入队，不代表运动已完成。

### 1. `launch/control/send_arm_target.py`：机械臂目标

`--deg`、`--rad`、`--home`、`--observation` **必须选择且只能选择一个**。

| 参数 | 输入／默认值 | 用法与作用 |
| --- | --- | --- |
| `--deg Q1 Q2 Q3 Q4 Q5 Q6` | 六个角度，单位 ° | 按 `xarm_joint1`～`xarm_joint6` 顺序设置绝对目标角。 |
| `--rad Q1 Q2 Q3 Q4 Q5 Q6` | 六个角度，单位 rad | 设置相同的绝对目标，输入使用弧度。 |
| `--home` | 不带值 | 回到配置中的 home；只移动机械臂，底盘和夹爪保持原状态。 |
| `--observation` | 不带值 | 进入推荐 real_intrinsics 观察位姿，约 `[-4,-94,-2.6,-0.5,34,-2.3]°`；只移动机械臂，不切换 Camera profile。 |
| `--max-speed-deg-s VALUE` | 默认 `45` °/s | 插值命令速度上限，可配合 `--deg`、`--rad`、`--observation`；需为有限正数，且小于所有 runtime joint velocity limits。`--home` 使用默认速度，不能指定不同值。 |
| `-h` / `--help` | — | 查看参数帮助。 |

GUI 会校验目标关节限位。输入最终统一转换为 rad，接口保持六轴绝对位置控制。

```bash
# 自定义六轴目标，以 30°/s 命令速度上限执行
python launch/control/send_arm_target.py --deg 2 -94 -2.6 -0.5 97.2 -2.3 --max-speed-deg-s 30

# 推荐观察位姿，以 20°/s 命令速度上限执行
python launch/control/send_arm_target.py --observation --max-speed-deg-s 20
```

### 2. `launch/control/send_gripper_target.py`：夹爪开度

| 参数 | 输入 | 用法与作用 |
| --- | --- | --- |
| `value` | 必填位置参数，范围 `[0,1]` | `0` 完全关闭、`1` 完全打开；中间值表示归一化开度，例如 `0.5`。直接写在脚本后，无 `--` 前缀。 |
| `-h` / `--help` | — | 查看参数帮助。 |

```bash
python launch/control/send_gripper_target.py 0.5
```

### 3. `launch/control/send_runtime_command.py`：底盘与 reset

先选择一个位置参数 `command`：

| `command` 选项 | 作用 |
| --- | --- |
| `base` | 发送 body-frame 底盘速度，可组合下方速度与持续时间参数。 |
| `stop` | 停止底盘并清除 remote command lease；不停止机械臂插值或改变夹爪目标。 |
| `reset` | 与键盘 `R` 相同，恢复 robot／scene 初始状态；机械臂回 home、夹爪打开、底盘速度清零，target 恢复初始位置。 |

以下参数只在 `command=base` 时使用；`stop`、`reset` 不需要附加参数。

| 参数 | 默认值 | 单位、范围与方向 |
| --- | --- | --- |
| `--vx VALUE` | `0` | m/s，范围 `[-1.5,1.5]`；正值前进，负值后退。 |
| `--vy VALUE` | `0` | m/s，范围 `[-2.0,2.0]`；正值向左横移，负值向右横移。 |
| `--wz VALUE` | `0` | rad/s，范围 `[-1.5,1.5]`；正值逆时针，负值顺时针旋转。 |
| `--duration SECONDS` | `0.5` s | 现实时间 lease，允许 `0 < SECONDS <= 5`；到期停止，继续驾驶需续发。 |
| `-h` / `--help` | — | 查看参数帮助。 |

三个速度可同时设置，均相对机器人当前朝向。数值必须有限；超出允许范围的请求会被拒绝。这些范围是仿真名义命令限值。

```bash
# 同时前进、向左横移和逆时针转向，lease 为 2 秒
python launch/control/send_runtime_command.py base --vx 0.05 --vy 0.03 --wz 0.05 --duration 2

# 停止底盘
python launch/control/send_runtime_command.py stop
```

底盘命令使用 Terminal 1 选择的 safety profile：contact 后会过滤继续压入的分量，反向退离仍允许；`manual_safe`／`legacy` 还保留近距离限速，`task` 没有接触前距离限速。

键盘运动会接管底盘；键盘停止、焦点切换和 reset 会清除 remote lease。键盘操作：`i/,` 前后、`j/l` 转向、`Shift+j/l` 横移、`k/Space` 停止、`r` reset。

## GUI 键盘：Base + Numpad Arm

点击主 viewport 获得焦点，**推荐 Num Lock ON**。底盘原键位保持：`i/,` 前后、`j/l` 转向、`Shift+j/l` 横移、`u/o/m/.` 组合运动、`q/z/w/x/e/c` 调速、`k/Space` 停止。`M` 保留原底盘功能。左手底盘与右手 Numpad 独立 held state，可组合使用。

初始 Arm 模式为 XYZ。`S` 切换 XYZ / RPY，清除 Arm 方向 held 状态并同步当前 EE pose；切换后重新按方向键。S 不影响 Base held command 或 Gripper。

| Numpad | XYZ 模式 | RPY 模式 |
| --- | --- | --- |
| Num8 / Num2 | EE +X / -X（前 / 后） | +Pitch / -Pitch（绕 arm-base Y） |
| Num4 / Num6 | EE +Y / -Y（左 / 右） | +Yaw / -Yaw（绕 arm-base Z） |
| Num9 / Num3 | EE +Z / -Z（上 / 下） | +Roll / -Roll（绕 arm-base X） |
| Num5 | Arm recover / hold；不回 home | 同左；不切换模式 |
| Num0 | Gripper close，g_cmd=0.0 | 同左 |
| Num. | Gripper open，g_cmd=1.0 | 同左 |

按住连续 jog、松开停止，多轴输入限制合速度。XYZ 保持 orientation，RPY 保持 position；两者均使用当前 `xarm_link_base` frame。主键区数字不控制 Arm/Gripper，普通 `.` 保留底盘功能；Num7/1/+/-/Enter 保留。Gripper 键只在按下边沿设置一次 target，不清除 Arm/Base held。碰撞或 IK 拒绝后先松开方向键，再按 Num5。Num5 只恢复 Arm，不 reset base、scene、target、occluder、camera 或 gripper；接触仍存在时新 jog 会再次停止。`R` 仍为 **whole scene reset**。详情见 [ARM_TELEOP.md](docs/archive_legacy_codex/design/ARM_TELEOP.md)。

例如以 0.03 m/s、10 deg/s 进行低速桌边探索：

```bash
python launch/mobile_manipulator_gui.py --device cpu --render-gpu 0 --scene open_table_50 --camera-preview --camera-profile real_intrinsics --arm-cartesian-speed 0.03 --arm-cartesian-angular-speed-deg-s 10
```

永久默认值可修改 `mobile_manipulator/config/values/arm.yaml` 的 `arm_cartesian_teleop_speed_m_s`（m/s）和 `arm_cartesian_teleop_angular_speed_rad_s`（rad/s），重启 GUI 生效。配置是请求速度；实际运动仍受关节命令速度、IK 跟踪和碰撞停止约束，较高速度可能触发 IK reject。

## 离线感知、本体过滤与预抓安全核验统一入口（exp16）

纯离线回放入口（不启动 Isaac Sim，支持串联 15H 感知绑定、16A 机器人本体过滤、B2/B1 过滤地图重建、16B 预抓轨迹独立安全核验、正负例汇总表与可视化）；完整分步与隔离环境说明见 [launch/experiments/exp16_replay_safety/COMMAND.md](launch/experiments/exp16_replay_safety/COMMAND.md)。

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
OUT=generated/experiments/exp16_replay_safety/$(date +%Y%m%d_%H%M%S)_exp16_replay_safety
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -O -B \
  launch/experiments/exp16_replay_safety/run_exp16_replay_safety.py \
  --out-dir "$OUT" \
  --gpu-maps-mode rebuild
```

## 原始 RGB-D 全新重规划、距离可信度与同步采集核查入口（exp17）

纯离线统一入口（不启动 Isaac Sim，按阶段串行调度隔离环境，完成 17A 距离可信度审计与 Codex 反例修正、17B 原始 RGB-D 全新 YOLOE/YOLO26 分割 → 15H/16A 绑定过滤 → B2/B1 过滤建图 → EdgeGraspNet → cuRobo 重规划 → 17A 独立核验与 17B-3 溯源匹配、以及 17C-2 仿真前置核查与对比可视化）；分阶段命令见 [launch/experiments/exp17_fresh_replan/COMMAND.md](launch/experiments/exp17_fresh_replan/COMMAND.md)。

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
OUT=generated/experiments/exp17_fresh_replan/$(date +%Y%m%d_%H%M%S)_exp17_fresh_replan
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl_cache_exp17 \
  python3 -B launch/experiments/exp17_fresh_replan/run_exp17_fresh_replan.py \
  --out-dir "$OUT" --stage all --seed 42 --max-attempts 2
```

## 合法初态、电子驻车保持与 C06 单幕纯观察入口（exp18）

独立入口目录 [launch/experiments/exp18_sync_observation/COMMAND.md](launch/experiments/exp18_sync_observation/COMMAND.md)，覆盖 18A 同步采集/NPZ 回读防伪与合法初态测试、18B 全场景与 `20 mm / 3°` 偏移包络离线预检及单次无头纯观察（支持 `--base-hold-mode electronic_hold` 复用已有 `compute_base_hold_velocity_body`）、以及 18C 帧身份/配对/`-O` 统计审计与隔离 GPU 环境单视/双视对比（可写命令须使用全新时间戳目录，严禁覆写已封存归档）。

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
OUT=generated/experiments/exp18_sync_observation/$(date +%Y%m%d_%H%M%S)_exp18_run
mkdir -p "$OUT/18b"
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -O -B \
  launch/experiments/exp18_sync_observation/precheck_18b_c06.py --out "$OUT/18b/18b_full_scene_precheck.json"
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -O -B \
  launch/experiments/exp18_sync_observation/run_18c_single_vs_dual_replay.py --out-dir "$OUT" --stage check_envs
```
