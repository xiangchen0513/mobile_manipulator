# 受限操作环境下移动机械臂自主抓取方法研究

全向移动底盘、xArm6、腕部 RealSense D435 与二指平行夹爪的研究平台。任务从机器人已到桌边或货架前、能看到指定目标的一部分开始。机器人需要找到能夹住目标的抓法，规划整条机械臂的运动，并将物体从受限空间取出、保持稳定。

[快速开始](#快速开始) · [场景与仿真](#场景与仿真) · [源码与模块](#源码与模块) · [实机数据](#实机数据) · [实验与验证](#实验与验证)

## 当前能做什么

| 环节 | 已有能力 | 使用边界 |
|---|---|---|
| 感知与建图 | RGB-D 采集与回放、受控或学习分割、多视角融合、局部点云与占据地图 | 预存掩膜须注明来源。未知区域不能直接当作自由空间 |
| 抓姿与可达性 | 居中与偏心解析抓取、VGN、EdgeGraspNet、GraspGen-X、ComfortRM4D、自研与 cuRobo IK | 保留抓姿本体及不同站位的评估记录。一次 IK 失败只说明该次求解未找到解 |
| 规划与物理执行 | 自研规划器、cuRobo 规划、独立有向包围盒（OBB）复核、Isaac Sim 连续抓取与持物退出 | 已有固定站位的物理取出案例。重构后完成了离线配对，物理复验待做 |
| 主动观察与移动 | 观察位姿、底盘站位候选、规则基线、早期固定底盘主动观察环境 | 何时补看、换抓法或移底盘仍在研究。高层策略和学习方法尚未定型 |
| 实机 | 可独立部署的只读采集器、实拍 RGB-D 离线回放与相机系点云处理 | 旧录像读取与合成消息已验证。新采集器现场联调、手眼外参和实机执行待验证 |

课题方向见[研究框架](RESEARCH_FRAMEWORK.md)，近期能力与限制见[平台进度](PLATFORM_PROGRESS.md)，待验证的取舍见[研究问题](RESEARCH_QUESTIONS.md)。查报告或接手实验请看[文档导航与共同规则](docs/README.md)。

## 快速开始

在仓库根目录运行。先用 Python 3.10、NumPy、SciPy 和 PyYAML 查询模块。以下命令无需启动 Isaac Sim、ROS 或 GPU。

```bash
python3 -B -m mobile_manipulator.modules categories
python3 -B -m mobile_manipulator.modules list --category grasp_generation
python3 -B -m mobile_manipulator.modules show offcenter_analytical
```

`categories` 查看 12 类能力。`list` 区分配置可切换、独立调用、只读回放、历史实验和预留接口。`show` 查看具体方法的输入输出、依赖、权重及限制。详细用法见[模块与场景指南](docs/research/20261222_module_guide.md)。

### 用货架盒子 C02 检查离线流程

以下示例使用本地实验数据。**仅克隆 Git 仓库不会得到回放、模型权重和全部仿真资产。** 若缺少输入，先从实验归档恢复相应目录。外部算法的版本、源码和权重获取方式见 [third_party/README.md](third_party/README.md)。

**第一步，生成抓姿。** 需要 `generated/experiments/exp04_batch1_diag/obs_replay_v1/C02_shelf_simple_box/` 中的在线观测。这里关闭可达图先验和后续规划，只检查双视角回放与偏心解析生成器。

```bash
python3 -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml \
  --set reachability.prior=none --set evaluate_four_stages=false
```

本地样例返回 `n_generated=38`。核对 `resolved_config` 和 `actual_backends` 可确认实际调用的方法。输出中的 `live_online` 表示本次依据回放重新生成候选，图像仍来自存档。

**第二步，检查一个固定抓姿的规划。** 另需 `generated/experiments/exp11_module_check/20261222_pre_refactor_baseline/fixed_plan_cases_baseline.json`。此命令独立读取已保存的抓姿和起始关节角，便于对照不同规划器。

```bash
python3 -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/plan_self.yaml
```

本地 C02 样例为 `off_0130`，`valid` 与 `independent_audit_valid` 均为 `true`。这两步不控制机器人，也不衡量自主选择或实际取出成功率。更多分割、IK、抓姿和规划对照见 [exp11 命令](launch/experiments/exp11_module_check/COMMAND.md)。

## 场景与仿真

两个主场景的操作面上表面都距地面 50 cm。可以在相同物体布局下对照开放空间和货架约束。环境结构由 [Scene](mobile_manipulator/scene/formal_scenes.py) 定义，目标、邻物、初始底盘位姿和观察序列由 [Scenario](mobile_manipulator/tasks/shelf_scenarios.py) 描述。

| 环境 | Python `get_scene_cfg` 别名 | GUI `--scene` 参数 | 几何特点 |
|---|---|---|---|
| 开放桌面 | `open_table_50` | `exp04_table50_mixed` | 无侧壁、背板和顶板 |
| 三层货架 | `constrained_shelf_35` | `exp04_rack35_mixed` | 操作层净高 35 cm，含侧壁、背板和顶板 |
| 空场调试 | `empty` | `empty` | GUI 默认场景 |

[场景入口](mobile_manipulator/scene/scene_cfg.py)保留 22 个原有 ID。GUI 的参数检查使用这组 ID。主场景依赖已转换的 YCB 资产，参见[资产准备脚本](launch/experiments/exp04_ycb_assets/prepare_ycb_assets.py)。

仿真基线为 Isaac Sim 4.5 与 Isaac Lab 2.1.1。先核对宿主机、显卡索引和显示设备，确认无其他 Isaac 实例。以下为单卡笔记本使用 CPU 物理与 GPU 0 渲染的 GUI 示例，服务器按 [GPU 配置指南](docs/reference/ISAAC_GPU_RUNTIME_GUIDE.md)调整。

```bash
conda activate env_isaaclab
python launch/mobile_manipulator_gui.py \
  --scene exp04_table50_mixed --camera-profile real_intrinsics --camera-preview \
  --device cpu --render-gpu 0 --kit_args="--/renderer/multiGpu/enabled=false"
```

GUI 用于观察和手动调试，自动实验有独立入口。键位与控制命令见 [COMMAND.md](COMMAND.md)。`real_intrinsics` 使用相机内参配置，手眼外参需单独核实。模型恢复可查[基础平台归档](docs/archive_legacy_codex/version_log/FOUNDATION_PRE_RL_FREEZE.md)。

## 源码与模块

项目包位于 [mobile_manipulator/](mobile_manipulator/)。按实验要替换的环节查找入口。

| 环节 | 入口 |
|---|---|
| 公共数据类型、夹爪几何、运行配置 | [contracts](mobile_manipulator/contracts/) · [config/values](mobile_manipulator/config/values/) |
| 场景、腕部传感器、输入来源 | [scene](mobile_manipulator/scene/) · [sensors](mobile_manipulator/sensors/) · [输入目录](mobile_manipulator/scene/inputs.py) |
| 分割、局部融合、在线回放 | [perception](mobile_manipulator/perception/) |
| 抓姿生成、适配、候选存储与评价 | [grasping](mobile_manipulator/grasping/) · [生成器](mobile_manipulator/grasping/generators/) |
| 正逆运动学、可达性与全臂规划 | [kinematics](mobile_manipulator/kinematics/) · [planning](mobile_manipulator/planning/) · [独立碰撞复核](mobile_manipulator/scene/usd_collision_validator.py) |
| 任务编排、执行、训练环境 | [tasks](mobile_manipulator/tasks/) · [control](mobile_manipulator/control/) · [sim](mobile_manipulator/sim/) · [envs](mobile_manipulator/envs/) |
| 离线真值评测、接触审计和可视化 | [evaluation](mobile_manipulator/evaluation/) · [viz](mobile_manipulator/viz/) |

[配置入口](mobile_manipulator/modules/pipeline.py)提供 `segmentation`、`grasp_generation`、`ik` 和 `full_plan` 四种运行模式。抓姿生成可选可达性先验。独立 IK 选项只影响独立求解，完整规划器有各自的内部 IK。使用外部模型时分别按需进入 `env_curobo`、`env_edgegrasp` 或 `env_graspgenx`，并核对实际源码和权重路径。

仿真公共动作约定为底盘车体系 `[vx, vy, wz]`（m/s、m/s、rad/s）、六轴绝对关节角 `q_cmd[6]`（rad）和夹爪 `g_cmd`（0 闭合、1 张开）。默认使用 [parallel 平行夹爪](docs/reference/PARALLEL_GRIPPER.md)。模型与运动学参考位于 [description/](description/)，变更前先读 [AGENTS.md](AGENTS.md)。

## 实机数据

NUC 上的 CarNav 负责设备驱动及现场控制。本仓库的 [real_io](mobile_manipulator/real_io/README.md) 可单独复制到 NUC，订阅已运行的相机和可选机械臂反馈。服务器读取采集目录做离线计算，代码无需导入 CarNav。第一阶段固定底盘，按停稳视角记录。

```bash
python3 -B -m mobile_manipulator.real_io.records captures/pose_01
```

将 `captures/pose_01` 换成已有的单视角记录目录。先检查帧数、时间戳差、有效深度比例和机械臂反馈覆盖。未验证手眼参考系和采样时序前，点云保留在相机光学系。详见[实机早期验证方案](docs/guides/20261222_real_hardware_plan.md)。

## 实验与验证

- **复现一次实验**　从 [launch/experiments/](launch/experiments/) 找到实验入口与 `COMMAND.md`。报告按目的分为[平台验证](docs/experiments/platform/README.md)与[研究实验](docs/experiments/research/README.md)，数据与日志位于 `generated/experiments/<实验编号>/<运行目录>/`。`generated/`、根目录 `assets/` 和第三方源码需单独保存与同步。
- **验证代码改动**　按 [tests/README.md](tests/README.md) 选择受影响的离线测试。查看[两轮模块验证](docs/experiments/platform/exp11_module_check/README.md)区分已测项目、历史差异和待复验项目。
- **解读结果**　分别记录候选是否存在、预算内能否选中、规划与独立审计是否通过、是否实际取出并保持、是否发生意外接触。动态物体真值只用于建场和事后评测。参考[候选与物理验收](docs/experiments/platform/exp09_batch6/20261221_2341_6cd.md)、[控制跟踪与保护中止](docs/experiments/platform/exp10_batch7/20261222_1023_7ab.md)及[持物退出净空](docs/experiments/platform/exp10_batch7/20261222_1028_7f.md)。
