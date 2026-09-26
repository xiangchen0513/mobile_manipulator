## Isaac Sim / Isaac Lab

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

### v0.2 URDF 导入 merge-fixed USD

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
