# RL-0 算法验证与 RL-1 运行核心提取评估

日期：2026-12-08。本轮仅验证算法环境并评估运行核心提取，没有实现主动视点任务、机器人 PPO 环境或训练。

## 1. 结果与工作区

- **RL-0 PASS**：SB3 2.7.1 依赖检查、一次 CPU CartPole 训练、保存/加载/推理及可视化均完成。
- **RL-1 方案完成，代码提取未实施（PARTIAL）**：实际代码的 Reset、安全停止和命令调度与交互层交织，完整提取超出局部搬迁范围。遵循本轮停止扩大重构的要求，交付下面的具体迁移方案。不能据此声称已有可供 Gymnasium 直接使用的独立运行核心。
- **Isaac 启动 0 次**，没有修改控制、安全、传感器、物理配置、场景或 GUI；未重复基础设施回归。
- 起点 `control-v0.2-beta` / `1c4ff2247169aa78ed89236a094749087787664b`；`foundation-pre-rl` 解引用为 `3c22bfa7dc9cd1f1a6fc5b973283127f83e773a1`。研究分支原指向该 Foundation commit，无独立开发提交；已快进到 `1c4ff22` 并切换至 `research/active-view-ppo`。
- 起始仅有用户提供的两份未跟踪设计文档，已保留并校验 SHA256。本轮没有 commit、tag、push，没有访问或修改 CarNav、env_curobo、curobo_mapping_demo 或第三方源码。

已完整阅读 [原研究设计](PPO_ACTIVE_VIEW_AND_STOPPING_DESIGN.md) 和 [V0 实施设计](PPO_ACTIVE_VIEW_V0_IMPLEMENTATION.md)，以 V0 理解后续需求；没有修改这两份设计。

## 2. 环境与依赖调整

本机双 RTX 3070 Ti（各 8 GiB），检查时空闲显存约 7826/7531 MiB；系统内存 62 GiB、可用约 58 GiB，无 swap。本实验仅使用 CPU、单线程 Torch，不初始化 Isaac 或运行 CUDA 测试。未来在该服务器启动 GUI 时仍按 AGENTS 使用 Physics `cuda:1`、渲染 GPU 1 和 single-GPU 渲染参数。

环境为 `/home/xiangchen/miniconda3/envs/env_isaaclab`：

| 项目 | 修改前 → 修改后 |
| --- | --- |
| Python | 3.10.21，未变 |
| PyTorch / 构建 CUDA | 2.7.0+cu128 / 12.8，未变 |
| Gymnasium | 1.2.0，未变 |
| Stable-Baselines3 | 2.9.0 → **2.7.1** |
| 必需的新增依赖 | pandas 2.3.3、pytz 2026.6、tzdata 2026.6 |
| Isaac Sim / Lab | 沿用 Foundation 4.5 / v2.1.1，未修改、未重新启动验证 |

修改前 `pip check` 仅报告 SB3 2.9.0 要求 torch ≥2.8 的冲突。dry-run 确认 2.7.1 支持当前 Torch/Gymnasium，但缺少 pandas 及其时区依赖；实际仅变动上表四个包。修改后 **`pip check` 退出 0：No broken requirements found**，全包版本对比没有其他变更。未使用 `--no-deps` 掩盖缺失依赖。

本轮实际安装命令（已执行，无需再次安装）：

```bash
conda activate env_isaaclab
python -m pip install --dry-run --no-cache-dir \
  --report generated/experiments/rl0_cartpole/environment/pip_dry_run.json stable-baselines3==2.7.1
python -m pip install --no-cache-dir stable-baselines3==2.7.1 pandas==2.3.3 pytz==2026.6 tzdata==2026.6
python -m pip check
```

依赖证据位于 `generated/experiments/rl0_cartpole/environment/`：`before.json`、`pip_freeze_before.txt`、`pip_check_before.txt`、`pip_dry_run.txt/json`、`pip_install.txt`、`after.json`、`pip_check_after.txt`。`after.json` 记录实际包版本差异和源码位置。原审计报告中的 SB3 2.9.0 冲突为历史事实，本节记录其后续解决状态。

SB3 源码根目录：`/home/xiangchen/miniconda3/envs/env_isaaclab/lib/python3.10/site-packages/stable_baselines3/`。学习时可读 `ppo/ppo.py`（更新算法）、`common/on_policy_algorithm.py`（采样/训练循环）、`common/policies.py`（策略/价值网络）、`common/buffers.py`（rollout 与 GAE）；均未修改或复制到项目。

导入时仍有环境中旧 Gym 的弃用提示，本实验实际创建的是 **Gymnasium CartPole-v1**；未为消除提示改动其他依赖。

## 3. CartPole 实验及查看方式

入口：[check_ppo_cartpole.py](../../tools/diagnostics/check_ppo_cartpole.py)。仅 CPU、单环境、seed=42，SB3 原版 PPO / MlpPolicy，策略与价值网络各 `[64,64]`；rollout=512、batch=64、epochs=10、lr=3e-4、gamma=0.99，其余显式参数保存在 `parameters.json`。这些是 CartPole 诊断配置，不是未来机器人 V0 的冻结配置。

训练预算上限 20,000；向下取整为完整 rollout，**实际 19,968 步、训练 1 次**。没有为了奖励达标追加训练。训练前评估同一个随机初始化网络的确定性策略，不是随机动作基线；训练后加载保存模型再评估，同用种子 1000–1009、每个 episode 上限 500 步。

| 指标 | 训练前 | 训练后（重新加载） |
| --- | ---: | ---: |
| 10 局回报均值 | 99.6 | 423.1 |
| 回报标准差（ddof=0） | 23.65 | 78.23 |
| 达到 500 步 TimeLimit 的局数 | 0 | 4 |
| GIF 展示的 seed=1000 | 132 步，失败终止 | 500 步，时间上限截断 |

同一批 500 个状态上，训练后内存模型与加载模型的确定性动作完全一致。程序退出 0；训练/评估/结果生成计时约 28.1 秒（不含最初导入）。这里的 PASS 指接口闭环正常，不设置奖励门槛；结果仍有失败与训练波动，单种子不能作为统计显著性或论文结论。

输出根：`generated/experiments/rl0_cartpole/run_20261208_seed42/`。

- [训练曲线与同种子评估](../../generated/experiments/rl0_cartpole/run_20261208_seed42/learning_and_evaluation.png)：左侧训练 episode 回报及 10 局滑动均值，右侧前后配对结果。训练最后尚未结束的 episode 不计入 Monitor 的完整 episode 曲线。
- [训练前 GIF](../../generated/experiments/rl0_cartpole/run_20261208_seed42/before.gif)、[训练后 GIF](../../generated/experiments/rl0_cartpole/run_20261208_seed42/after.gif)：同一评估种子，约 2.7/10 秒，25 fps，每隔一个仿真步采样；可在浏览器/图片查看器打开。GIF 循环播放不代表额外实验。
- `before.zip` / `after.zip`：训练前后权重；`evaluation_before.json` / `evaluation_after.json`：每局回报、步数、terminated/truncated。
- `parameters.json`、`summary.json`、`monitor.csv`、`progress.csv`：参数、结果、训练 episode 和优化指标。
- 上一级 `training_20261208.log`、`process_20261208.json`：完整输出、实际命令与退出码。

复现训练（**会启动一次新的训练**，本轮未重复执行）：

```bash
conda activate env_isaaclab
cd ~/isaac/projects/mobile_manipulator
python tools/diagnostics/check_ppo_cartpole.py --timesteps 20000 --seed 42
```

默认创建新时间戳目录；指定 `--out` 时目录必须不存在，避免覆盖实验或追加训练。只加载模型并导出一局新 GIF：

```bash
python tools/diagnostics/check_ppo_cartpole.py \
  --replay generated/experiments/rl0_cartpole/run_20261208_seed42/after.zip --seed 1000
```

独立 `--replay` CLI 本轮未另行执行；其使用的加载、推理和 GIF 路径已在唯一一次训练流程中执行。产物在 Git 忽略目录，未纳入 Git；需要长期保留时须与未来代码提交一起另行备份。

## 4. RL-1 实际耦合与停止扩大的依据

当前调用关系仍为：GUI / Mission 入口 → `launch/mobile_manipulator_gui.py:Demo` → assets / control / scene / sensors。没有 `mobile_manipulator/sim/`，也没有新增空目录或给原 Demo 套壳充当核心。

| 实际源码位置（当前版本） | 耦合与提取风险 |
| --- | --- |
| GUI 顶层约 181–213 行 | 解析全局 args，创建 AppLauncher 后才导入 Isaac 类型。直接 import 此入口会启动应用；提取时必须保留启动先于 Isaac import 的顺序。 |
| `Demo.__init__` 223–388 | 世界/机器人/相机、首次 reset、ContactObservation、Teleop、Keyboard、Socket 服务混在同一初始化链；headless 只减少界面订阅，仍创建交互对象。 |
| `Demo.reset` 436–485 | 清 Socket 队列、取消旧命令、推进安全代次、清按键/Teleop latch，再复位机器人/场景/相机并沉降 240 步。遗漏交互状态清理会使 Reset 后旧意图重新生效。 |
| `update_contact_safety` 516–544 | 通过 Teleop 读取实际 q，触发时取消 Arm 命令、同步 Teleop/latch、清夹爪意图、通知 Socket，并立即写 Hold。只搬物理代码会拆断停止链。 |
| `process_runtime_commands` 546–614；`step` 643–763 | Socket 仲裁、键盘抢占/墙钟租约、Teleop、目标推进、物理步进、相机、接触停止同处一条循环；完成通知与重新启用键盘也嵌入其中。 |
| `Demo.close` 786–803 | 接触资源、底盘停止与 Teleop 保存、Socket、Preview、Keyboard 一起清理；应用关闭还由入口负责。 |
| `tasks/ground_truth_grasp.py:stage_base_at_table` | 直接写 `demo.keyboard.direction/linear_speed` 和 `legacy_base_staging`；不能仅更换 Demo 类名就让 Mission 独立运行。 |
| grasp / occlusion / `sensors/wrist_camera_demo.py` | 从 `demo.runtime_server.limits` 取得关节限位；RGB-D Mission 还访问 `demo.keyboard.window` 的焦点事件。 |

已有可复用能力包括 `ArmTargetState`、`GripperTarget`、`PlanarBaseController`、`ContactSafety`、ContactObservation/RuntimeBaseSafety、TabletopScene、WristCamera 和机器人配置。它们不需要重新实现。阻塞在生命周期编排和命令所有权，而非缺少控制器。

若只搬 `sim.step()` 或场景初始化，未来调用方仍需 GUI 才能安全发命令、Reset 与处理接触；若复制另一条简化步进链，则容易遗漏安全停止。因此不将这类局部包装标为 RL-1 完成。实际独立化需修改 Demo 的多个核心方法及上述 Mission 调用点，本轮按预设边界停止实施。

## 5. 最小分阶段提取方案（未实施）

1. **先明确命令所有权。** 从 `process_runtime_commands` / `queue_keyboard_gripper_target` / Reset 中提取进程内 Base/Arm/Gripper 提交和取消路径，关节限位由机器人状态提供。键盘、Socket 只负责输入翻译、优先级和远程租约；复用现有安全代次、命令结果与取消语义，不新建消息框架。任务读取 core 的限位，不再借用 Socket 对象。
2. **再移动生命周期与物理循环。** 建议只新增 `sim/runtime.py:SimulationRuntime`，组合已有模块。接收明确配置及外部 App 生命周期，不解析 CLI、不创建窗口/键盘/Socket、不 import PPO/tasks。将 `__init__` 中资产/场景/传感器/控制构建及 `reset`、状态读取、接触处理、物理 `step`、底层释放搬入；实际 q 直接从 robot 读取。接触取消和 Hold 先在核心完成，交互层再同步 latch/结果显示。
3. **GUI 保留薄交互层，修正少量任务依赖。** 留下参数解析、AppLauncher、按键、Socket、Preview 停靠、焦点事件和墙钟限速。核心 Reset 之前清空输入队列，之后按现有沉降条件启用交互；保留任务安全 ticket。`stage_base_at_table` 改用进程内 Base 命令，抓取执行不用键盘驱动。不要重写抓取算法或移走真值评价到核心。

必须保持的顺序：命令仲裁 → Teleop/目标推进 → Safety 过滤 → Base/Arm/Gripper 写入 → `sim.step` → robot 更新 → 视觉/scene/camera → 接触观测 → Base/Arm/Gripper 立即停止 → 状态/现有不变量检查。Reset 的取消、清零、复位与沉降顺序同样保持；不能以提取为由删除断言或放宽安全条件。

拟提供的最小能力是进程内提交原 Common Action、读机器人状态/执行状态、安全 ticket、单物理步、Reset、相机帧、释放资源。命名待真正提取时确定；不要提前建设通用事件总线、异步服务或一套新控制协议。

**时序契约：**

- physics step 是固定 DT 的控制/物理更新。
- sensor frame 按相机 update_period 产生；当前 `WristCamera.update/reset` 已有 `epoch`、`last_frame`、`sample_time_s`，Reset 清失效帧但不会为每局重新创建相机。后续应组合实际 RGB、optical Z、K、外参及这些帧标识形成同帧读取接口。
- decision step 是未来任务层执行一个视点/COMMIT 的完整过程，可包含多个 physics step、稳定等待和新帧等待。以 epoch/frame 判断新鲜度，不能读缓存旧帧作为新观察；动作成本用仿真时间。不能把一次 PPO 决策等同一个物理步。

下轮若授权提取，先针对命令取消/Reset 的离线契约及一个独立核心代表场景烟测验证；保持单实例预算。没有本轮的运行证据证明上述新核心已经可用。

## 6. V0 与现状的差距及后续顺序

V0 对原设计的简化方向与工程相符：固定底盘、parallel、4–6 个有限视点、结构化观测、普通 MLP-PPO、COMMIT；无需等待 cuRoboV2。原设计的蓝目标/红障碍、地图/LSTM/动态 mask/变时长折扣不强加到 V0。

当前仍缺：实际可用的视点及安全转移路径、可靠 RGB-D 目标/障碍估计、累计观测、视觉驱动的抓取候选、任务 episode 和 Gymnasium 适配。`experiment1_table50` 加载 PASS 不代表其视点或抓取全可行；必要时选已有 40 cm 几何建立独立任务配置，不篡改历史场景。

建议下一步按依赖推进：

1. 完成上述 RL-1 核心解耦，保留 Foundation 行为。
2. RL-2：少量确定性布局与候选视点；先规则选择视点，获取同帧 RGB-D/K/外参并检查轨迹段。端点 IK 成功及接触后 Hold 都不能证明整条轨迹安全。
3. RGB-D 颜色分割/反投影与可解释中心估计、有效性和累计特征。部分可见表面质心不等于方块真实中心；已知尺寸先验可用，隐藏物体真值不能补缺测。先验证观察闭环再随机化。
4. RL-3：分离 C2 的真值候选和物理执行，建立简化视觉抓取后端。现有 `ground_truth_grasp.py` 只能作为明确标注的 oracle 基线；观察结果必须实际影响候选/抓取结果。
5. RL-4：离散 VIEW + COMMIT、预算/终止、规则基线、Gymnasium 单环境；真值只用于 evaluator/奖励，禁止将整个 info 或对象真值灌入 Actor。Robot–Object 允许接触的 Safety-2A 不等于允许扰动遮挡物，后者属于任务失败规则。
6. RL-5：再接原版 SB3 PPO，展示动作概率、访问历史、观察次数和真实抓取结果。先小规模闭环，不把 CartPole 成果当作机器人学习成果。

本轮未锁定网络/奖励/布局参数，未增加 cuRobo、LSTM、地图、动作掩码、COMMIT 实现或新抽象目录。未来简单离散 Gymnasium Env 可直接接 SB3，不必为单环境主动视点强行采用 IsaacLab 的批量 Tensor/VecEnv wrapper；该适配仍需实际实现验证。

## 7. 验证范围与交付清单

| 本轮检查 | 结果 |
| --- | --- |
| dry-run、安装后包差异、pip check、SB3/Torch 导入 | PASS；只改四个已说明的包 |
| CartPole 一次训练、同种子前后各 10 局、模型重载 | PASS；19,968 训练步，500 个状态动作一致，退出 0 |
| 曲线和 GIF 产物 | 已生成；曲线已查看，GIF 可解码，450×300、67/251 帧 |
| 新脚本语法、`git diff --check` | PASS |
| 机器人核心提取/新接口离线测试/Isaac 烟测 | NOT RUN：本轮没有实施核心代码提取；Isaac 0 次 |
| 历史场景、抓取、控制、Safety、完整回归 | 未运行；不在本轮改动范围 |

历史 Foundation 运行证据及用户人工验证继续见 [Foundation 运行验收](../version_log/FOUNDATION_PRE_RL_RUNTIME_VALIDATION.md)，没有改写为本轮 PASS。

本轮新增受版本管理候选文件仅：`tools/diagnostics/check_ppo_cartpole.py`、本文。两份用户设计文档仍原样未跟踪；生成结果位于 ignored `generated/experiments/rl0_cartpole/`。最终工作区有上述四个未跟踪文件，无 tracked 修改、无暂存；当前研究分支 HEAD 仍为 `1c4ff22`。没有自动提交或进入后续主动视点开发。
