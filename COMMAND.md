## Isaac Sim / Isaac Lab 操作

### 腕部 RGB-D 相机（C1）

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python launch/mobile_manipulator_gui.py --scene tabletop40 --enable_cameras
python launch/mobile_manipulator_gui.py --scene empty --enable_cameras
# 以下独立diagnostic会自行启动GUI并自动加--enable_cameras；不要与另一个GUI同时运行。
python tools/diagnostics/check_wrist_camera.py
python tools/diagnostics/check_wrist_camera.py --arm-speed-deg 30  # 显式override，默认45°/s
python tools/diagnostics/check_wrist_camera.py --scene empty
# Camera开启时的C0场景/控制回归
python tools/diagnostics/check_tabletop_scene.py --enable_cameras
```

不加`--enable_cameras`时保持原有无sensor流程。输出保存在`generated/c1_camera/<timestamp>/`，包含RGB PNG、raw metre Z-depth NPY、depth预览和pose/K metadata；当前diagnostic沿用GUI，不支持`--headless`。详见 [CAMERA_INFRASTRUCTURE.md](docs/design/CAMERA_INFRASTRUCTURE.md)。

### 场景选择（C0）

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python launch/mobile_manipulator_gui.py                     # default empty
python launch/mobile_manipulator_gui.py --scene empty
python launch/mobile_manipulator_gui.py --scene tabletop40
```

`tabletop40` 添加40 cm静态桌和一个dynamic target；R/socket reset也恢复target。尺寸和边界见 [SCENE_INFRASTRUCTURE.md](docs/design/SCENE_INFRASTRUCTURE.md)。基础场景与控制检查：

```bash
python tools/diagnostics/check_tabletop_scene.py
python launch/mobile_manipulator_gui.py --scene empty --smoke
```

### 安全诊断与可视化任务示例

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python tools/diagnostics/check_base_table_safety.py
python tools/diagnostics/check_arm_motion_safety.py
```

`launch/missions/` 只放带 GUI、可观察的数字排序 tutorial；自动 PASS/FAIL 检查放在 `tools/diagnostics/`，新运行证据放在 `generated/evidence/`。tabletop40 guard 只在该 scene 启用，边界是临时任务安全范围。共享任务逻辑只在确有复用时抽入 `mobile_manipulator/tasks/`。

### C2 真值抓取

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python launch/missions/01_ground_truth_grasp.py
python tools/diagnostics/check_ground_truth_grasp.py
```

Mission 完成一次抓取后会保持窗口供观察；自动 diagnostic 连续执行三轮并自行关闭 Isaac。请勿在前一个 Isaac 实例仍打开时启动另一个。C2 的抓取语义、几何计算和验收条件见 [GROUND_TRUTH_GRASP.md](docs/tasks/GROUND_TRUTH_GRASP.md)。

C1 camera 人工可视化待办保留为未来 `02_wrist_camera_rgbd.py`。

### Runtime 实时命令（控制已启动 GUI 中的同一台机器人）

Terminal 1：先启动 GUI，并保持运行。

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python launch/mobile_manipulator_gui.py
```

Terminal 2：发送六轴绝对目标（joint1…6），默认平滑插值、45°/s。普通开发速度唯一配置为 `ARM_CONTROL_CFG.development_motion_speed_rad_s`（π/4 rad/s）；不修改 actuator limit 或 Beta1 固定轨迹。

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python tools/control/send_arm_target.py --deg 2 -99 -6.6 2.5 101.2 -5.3
python tools/control/send_arm_target.py --rad 0.035 -1.728 -0.115 0.044 1.766 -0.093 --max-speed-deg-s 30
python tools/control/send_arm_target.py --home
python tools/control/send_gripper_target.py 1.0  # open
python tools/control/send_gripper_target.py 0.5  # intermediate
python tools/control/send_gripper_target.py 0.0  # closed
python tools/control/send_runtime_command.py reset
```

`--home` 只平滑回机械臂 home，不重置底盘或夹爪；`reset` 与键盘 R 共用整机 reset，取消轨迹和待处理命令，夹爪恢复 open（g=1）。
Arm/gripper 各自 latest-target-wins，不互相覆盖。夹爪 g∈[0,1] 是连续位置指令，0 closed、1 open；只 command driver，followers 由 mimic 联动。`accepted` 仅表示已入队，不是到达/settling PASS。
仅限 localhost 开发/操作调试；GUI 必须已运行，端口占用会明确报错。

### 任意 xArm 六关节目标验证

从正式 home 初始化；角度顺序为 joint1…6。默认无窗口、平滑插值，复用统一development命令速度上限45°/s。

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python tools/diagnostics/check_arm_target_pose.py --deg 2 -99 -6.6 2.5 101.2 -5.3 --mode linear --plot

python tools/diagnostics/check_arm_target_pose.py --rad 0.035 -1.728 -0.115 0.044 1.766 -0.093 --mode linear
```

`--deg` / `--rad` 二选一；`--max-speed-deg-s` 调整插值命令速度；`--gui` 显示窗口。
`--mode step` 突然下发目标，仅用于瞬态诊断。每次结果独立保存到 `generated/arm_target_pose/`。

普通开发速度使用范围：

| 入口 | 默认/override |
| --- | --- |
| GUI runtime arm target / arm_home、`send_arm_target.py` | 统一默认；target 可用 `--max-speed-deg-s` override，home 使用默认 |
| `check_arm_target_pose.py` | 统一默认；`--max-speed-deg-s` override |
| `check_wrist_camera.py` | 统一默认；`--arm-speed-deg` override |
| `check_tabletop_scene.py` | 通过 runtime client 继承统一默认 |
| Beta1、`demo_gui_smoke.py` | 保留固定回归命令；不随 development 默认速度调整 |
| arm hold / joint velocity、gripper mimic diagnostics | 固定 hold / A/B 实验，无普通插值速度；保留历史条件 |
PASS 表示当前仿真平台稳定到达，不代表无自碰撞（当前关闭）或经过碰撞感知规划。

### Isaac Sim GUI 遥控移动机械臂

在本机桌面终端运行，点击 viewport 后操作。

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python launch/mobile_manipulator_gui.py
```

i / ,：前后；j / l：原地转向；Shift + J / L：左右横移。

q / z：同时调线速度和角速度；w / x：调线速度；e / c：调角速度。

k / Space：停止；r：复位。按住运动键移动，松开停止。详细说明见 README。

### 生成 v0.2 标准 URDF 和 Isaac 专用 URDF

仅在需要重新生成模型时运行，会覆盖对应 generated 文件。脚本自动加载 ROS Humble 和 CarNavSim 环境，使用系统 Python，无需激活 Isaac 环境。

```bash
cd ~/isaac/projects/mobile_manipulator
bash tools/model/generate_urdf.sh --v02
```

输出：`generated/mobile_manipulator_v02.urdf` 和 `generated/mobile_manipulator_v02_isaac.urdf`。

### v0.2 URDF 导入并合并 fixed joint 的 USD

使用上一步生成的 Isaac 专用 URDF；保留项目已有的 unmerged v0.2 USD，导入工具的结构比较会读取它。无 GUI，需 Isaac 环境。输出已存在时会拒绝覆盖，此处不提供覆盖命令。

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python tools/model/import_usd.py --v02 --merge-fixed
```

输出：`assets/mobile_manipulator_v02_merged.usd`，还需下一步后处理。

### v0.2 USD collisionfix 后处理

需要已有 merged USD、`generated/merge_fixed_frame_validation_v02.json` 和有效的 `generated/primitive_collision_diagnostic_v02.json`。仅在目标 collisionfix 文件不存在时可运行；已有文件会拒绝覆盖。无 GUI。

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python tools/model/import_usd.py --v02 --merge-fixed --postprocess-only
```

输出：`assets/mobile_manipulator_v02_collisionfix.usd`。迁移模型时保留整个 assets 目录及依赖层。以上是分阶段工具，不是一键重建流程。


### 正式 gripper mimic 后处理与 Beta3

新建 collisionfix 的上述 postprocess 已包含正式 mimic 参数；对于已有资产可幂等更新：

```bash
python tools/model/import_usd.py --v02 --merge-fixed --postprocess-only --finalize-gripper
python tests/test_gripper_position_control.py > generated/beta3_finalization/beta3.log 2>&1
python tests/summarize_beta3.py --log generated/beta3_finalization/beta3.log
```

当前使用 G1 geometry 作为 G2 的 functional surrogate，Beta3 只验收 free-space 位置控制。
