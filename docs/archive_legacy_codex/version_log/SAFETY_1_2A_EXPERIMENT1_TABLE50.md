# Safety-1/2A 与第一版论文场景归档（2026-10-12）

本次整理归档此前未提交的共享安全执行机制、角色策略及已验证的 Camera Preview 停靠，并建立 `experiment1_table50`。GUI 接触恢复死锁仅记录到根目录 [代办.md](../../代办.md)；另一项待办是 README 实际状态机说明。本轮未实施人工退离、修改按键或补写 README 状态机正文。根目录待办文件是本次用户明确指定的文档规则例外。

## 工作区核对与归属

开始时 HEAD 为 `7c231bc860eb73a78387d219b3506f53d579962f`，`git status --short` 有 22 个 modified、7 个 untracked；开始及收尾格式检查均通过。既有 `v1.0.0` 保留，不创建、移动或删除 tag。

Safety-2A 的 `static_and_git.json` 与 `baseline.json` 提供源码 SHA256：当前安全代码、测试、诊断和任务代码与记录一致；GUI 去除本会话已验证的 Preview 布局增量后，也与该记录一致。新增场景前保存了全部旧 preset 和保护文件哈希；修改后全部旧配置逐项相等，GUI、builder、README、Teleop、安全策略、相机/Arm/Gripper 配置保持本轮开始时的内容。未发现需清理或丢弃的无关/状态不明文件。

| 归属 | 内容与依据 |
| --- | --- |
| 已有 Safety-1 | 共享 ContactSafety、Arm/Gripper gate、Runtime 队列隔离、任务失败传播、Teleop 接入；自动化证据存在，物理/人工限制如实保留 |
| 已有 Safety-2A | 实体角色、ContactPolicy、CPU/GPU 身份采样及定向诊断；源码哈希与记录一致，CPU/CUDA 角色及真实抓取兼容性证据存在 |
| 已有 GUI Preview | 仅停靠布局及文档；本会话此前 Isaac Sim 4.5 实测 Stage/Preview dock ID 均为 3，相机路径和 RGB/Depth 正常 |
| 已有工程规则/命令 | AGENTS.md 与本会话用户提供的长期规则一致；COMMAND.md 的设备示例使用已有入口和有效参数 |
| 本轮新增 | 代办.md、新场景 preset、5 项轻量测试、新场景几何诊断、命令/场景说明与本记录 |
| 归档文档更正 | ARM_TELEOP.md 旧 Safety-1 段落仍称 Occluder/其他 Target 接触危险；按现有 Safety-2A 源码更正为角色语义，不修改安全规则 |

## 场景与验收

入口：`launch/mobile_manipulator_gui.py --scene experiment1_table50`，完整用户命令见 [COMMAND.md](../../COMMAND.md)。配置通过 frozen dataclass `replace` 独立派生自 `occlusion40_wide`，共用原 builder；未注册 `experiment2_shelf`。

桌板尺寸（x × y × z）为 **0.60 × 1.60 × 0.02 m**，上表面 0.50 m、下表面 0.48 m、中心 0.49 m。四根桌腿为 0.04 × 0.04 × 0.48 m，底部为地面、顶部连接桌板下表面；腿横截面、边角和 XY 布局不变。可视与碰撞共用原 Cuboid 几何，实际 bounds 一致。

红块尺寸保持 0.05 m cube，XY=(1.00, 0)，初始中心 Z=0.527 m，沿用 2 mm reset 净空；通过真实重力与接触落桌，最终中心 Z≈0.524999976 m、底面 Z≈0.499999976 m。蓝块保持 0.045 × 0.08 × 0.12 m、XY=(0.95, 0.04)，中心 Z=0.56 m、底面 Z=0.50 m。颜色、角色、碰撞、质量、材质与机器人尺寸/安装关系不变。

旧 `occlusion40_wide` 上表面 0.40 m、厚度 0.04 m、中心 0.38 m、腿高 0.36 m、红块初始 Z=0.427 m、蓝块 Z=0.46 m 全部保留。全部 5 个旧 preset 与本轮开始时保存的配置逐项相等。

抓取高度/抬升条件和目标初始高度已读取 `scene.cfg.table_height`；蓝块旧配置中的绝对 Z 仅在新 preset 中按桌高派生。旧 Mission/诊断的场景限制保持，不把旧 40 cm PASS 复用于新高度的构型可行性判断。

## 实际验证及限制

- 静态配置/注册/不可变性与旧 preset 完整对照 PASS；23 个修改/新增 Python 文件语法检查及新增诊断语法检查 PASS；Markdown 相对链接与 `git diff --check` 检查。
- `python -m unittest tests.test_experiment1_scene tests.test_contact_policy tests.test_contact_safety -v`：46 项 PASS，其中新场景 5、Safety-2A 18、Safety-1 23；一次执行约 0.1 s（不含解释器启动），日志保留在 `/tmp/experiment1_unit_tests.log`。
- `python tools/diagnostics/check_experiment1_scene.py --device cuda:0 --kit_args="--/renderer/multiGpu/enabled=false"`：一次 GUI 加载，外层 180 s 上限；复用实际 Demo，读取桌板/四腿/红蓝块实际 USD 与 enabled collider bounds，静置 120 physics steps。PASS；App 启动后约 4.57 s，含 App 全过程约 16 s。末 30 步红块位置 range≈1.19e-7 m，Safety=NORMAL，未下发任何运动命令。
- 几何原始结果：[geometry.json](../../generated/evidence/experiment1_table50/20261012_225313_873578/geometry.json)；日志 `/tmp/experiment1_geometry.log`。仅保留本 Markdown 结论及源码，不将 ignored evidence、日志或缓存加入 Git。
- 宿主为双 RTX3090，预检空闲显存约 22.9/23.5 GiB；根盘 `/dev/sdb2`、Home `/dev/sdb3` 正常挂载，所读日志未见二者断连/I/O 错误。启动前无 Isaac 实例，验证正常退出后无 Isaac GUI/仿真进程；独立 telemetry helper 不属于仿真实例。此前异常重启根因未在本轮诊断。

复用的历史证据：Safety-1 `generated/evidence/safety_1_unified_stop/20261012_123054_873213/summary.json` 明确为 PARTIAL（自动化实现路径通过，实体 GUI 键盘验收未完成、Hold 物理漂移根因未确认）；Safety-2A `generated/evidence/safety_2a_collision_roles/20261012_152107_645453/safety_2a_summary.json` 为 PASS_WITH_LIMITATIONS，CPU/CUDA 角色及 CUDA 真实抓取兼容性通过。本轮定向单元测试补充当前源码验证，没有重跑历史物理回归。

NOT RUN：新桌高下的观察/抓取构型可行性、所有 Mission、完整 CPU/CUDA 回归、高速碰撞、尚未实现的人工退离、PPO/cuRobo、其他新实验场景。物理漂移、通用自碰撞等历史限制不因本次提交而宣称解决。

## 本次提交文件清单（按文件显式暂存）

```text
AGENTS.md
COMMAND.md
代办.md
docs/design/ARM_TELEOP.md
docs/design/CAMERA_INFRASTRUCTURE.md
docs/design/COLLISION_WORKSPACE.md
docs/design/CONFIGURATION.md
docs/design/SCENE_INFRASTRUCTURE.md
docs/version_log/SAFETY_1_2A_EXPERIMENT1_TABLE50.md
launch/control/send_runtime_command.py
launch/mobile_manipulator_gui.py
mobile_manipulator/control/arm_target.py
mobile_manipulator/control/contact_safety.py
mobile_manipulator/control/gripper_target.py
mobile_manipulator/scene/collision_geometry.py
mobile_manipulator/scene/contact_observation.py
mobile_manipulator/scene/contact_policy.py
mobile_manipulator/scene/gpu_contact_reports.py
mobile_manipulator/scene/scene_cfg.py
mobile_manipulator/sensors/wrist_camera_demo.py
mobile_manipulator/tasks/ground_truth_grasp.py
mobile_manipulator/tasks/ground_truth_grasp_rgbd.py
mobile_manipulator/tasks/occlusion_scene.py
mobile_manipulator/tasks/safety.py
mobile_manipulator/teleop/arm_cartesian.py
mobile_manipulator/teleop/keyboard.py
mobile_manipulator/teleop/runtime_command_server.py
tests/test_contact_policy.py
tests/test_contact_safety.py
tests/test_experiment1_scene.py
tools/diagnostics/check_experiment1_scene.py
tools/diagnostics/check_safety_1.py
tools/diagnostics/check_safety_2a.py
```
