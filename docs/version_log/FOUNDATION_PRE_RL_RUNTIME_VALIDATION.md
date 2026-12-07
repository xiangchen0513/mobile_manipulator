# Foundation GPU 启动与限定范围运行验收

日期：2026-12-07；起点 `0b3fdcb3b7a9db7debec159a0facc4d33a07b074`，分支 `control-v0.2-beta`。本轮用户明确缩减验收范围：以 GPU 启动改动影响面为准，结合用户人工验证与历史证据完成 Foundation 收尾，**不宣称所有历史功能在新版本上重新自动验收**。

## 1. 改动与审计结论

原 GUI 已将 `args.device` 正确传到实际 `SimulationCfg`，Mission01/02 也委托 GUI；未发现该链路遗漏 Physics device。Lab 2.1.1 AppLauncher 默认同时设置 active_gpu/physics_gpu，无法仅通过 --device 清楚表达 CPU/GPU Physics 与独立 RTX 渲染选择；原日志也没有读回最终 Kit 配置。

本轮只增加：

- `mobile_manipulator/config/launch_device.py`：独立的可选 `--render-gpu` 转 Kit activeGpu；保留原 kit_args，仅补充缺少的设置，重复/冲突参数报错；缺省关闭 multiGpu，不硬编码设备编号；打印请求与实际配置。
- GUI 解析新增参数并调用公共模块。原 SimulationCfg/device 传递、控制、安全与物理流程不变。Mission 无需复制选择逻辑，原参数转发路径通过离线检查。
- `tools/diagnostics/check_isaac_runtime.py`：不加载机器人/任务，动态方块落地、有限步数、CPU/GPU 状态读回和退出监督。外层普通 Python 检查唯一 Isaac 子进程的报告与真实退出码；不创建第二个仿真。
- 9 个启动契约测试；更新 AGENTS、COMMAND、README、启动指南与架构审计的当前状态。

YAML 数据结构/默认 parallel、所有模型和物理参数、Common Action、Safety、任务实现、第三方源码、SB3/Conda 依赖均未修改。没有提取 SimulationRuntime 或编写 RL。

## 2. 环境与设备证据

实测双 RTX 3070 Ti：GPU 0 PCI 1a:00.0 非显示，GPU 1 PCI 67:00.0 显示活动。内核 6.8.0-138-generic，驱动/NVML 可正常查询、580.196.07 一致。初始空闲显存约 7826/7276 MiB，内存 62 GiB、available 57 GiB，无 swap。CUDA_VISIBLE_DEVICES 未设置。宿主 /dev/sdb2 根目录与 /dev/sdb3 home 为 rw；所查内核错误包含 DMAR/ACPI 等启动信息，未据此修改系统或认定唯一故障原因。

env_isaaclab：Python 3.10.21、Isaac Sim 4.5、IsaacLab v2.1.1 / Python 包 0.41.3、PyTorch 2.7.0+cu128。本轮两卡分别执行 64×64 CUDA 矩阵乘法 PASS；PyTorch 构建 CUDA 12.8，nvidia-smi 的驱动 CUDA 支持版本不能当成 PyTorch 实际运行时。

默认测试使用渲染 GPU 1；GPU Physics=`cuda:1`，CPU 模式=`cpu`。Kit 读回 activeGpu=1、multiGpu=false，Physics/device 和刚体状态张量分别与请求一致。GPU 0 Physics + GPU 1 渲染、笔记本及双 3090 本轮没有运行验证，代码不禁止其显式选择。

## 3. 证据分级与测试结果

### 用户人工确认（用户提供，不冒充 Codex 自动测试）

- 独立临时 `/tmp/isaac_runtime_test.py` 的 A：GUI GPU1/GPU1；B：GUI GPU1/CPU；C：headless GPU1 Physics，正常。
- 显式 Kit activeGpu=1、multiGpu=false 后，empty 及基础控制正常。
- experiment1_table50 完整场景及 RGB-D preview 正常。
- Mission02 真值物理抓取正常。

人工原始日志不全部具备，由用户本轮陈述作为证据来源；不反推这些人工测试已包含所有历史阈值。

### 本轮自动化（实际执行）

| 项目 | 结果与边界 |
|---|---|
| 启动/配置离线 | **19 PASS**：9 项启动契约 + 10 项原配置测试，未改快照/阈值；Mission01/02 转发、冲突检查、CPU/渲染独立选择均覆盖 |
| 双卡 PyTorch CUDA | **PASS**，每卡一次小矩阵计算；不是性能或渲染基准 |
| 最终独立诊断 GUI GPU | **PASS**，120 步；实际 cuda:1，初始 z≈0.997057 m，最终≈0.050000 m；worker/外层退出 0 |
| 最终独立诊断 GUI CPU | **PASS**，120 步；实际 cpu，渲染 GPU1，最终 z≈0.050000 m；退出 0 |
| 最终独立诊断 headless GPU | **PASS**，120 步；实际 cuda:1，最终 z≈0.050000 m；退出 0 |
| empty 控制（缩减前已执行） | **分项 PASS、原 harness 整体 FAIL**：前进约 0.05103 m，机械臂最大误差 0.001918 rad，夹爪实际开/中/闭≈0.043/0.0215/0 m；随后任务包装器因 Reset 正常取消而抛异常，未改写该失败记录 |
| empty Reset 定向补测（缩减前已执行） | **PASS**：确认 Reset 取消旧任务票据，reset_count=1、夹爪恢复打开、截图，退出 0；没有重跑前述控制步骤 |
| 修改后 GUI 的 50 cm + RGB-D 集成烟测 | **PASS**：加载后 65 步（60 步 + 新帧等待），640×480 RGB uint8 / depth float32，307200 个有效深度像素，范围 0.131176–0.419405 m；App 后约 7.94 s、退出 0、宿主无残留；不重验几何/运动/抓取 |
| 物理/配置保护 | **PASS**，29 个 assets/description/YAML 文件 SHA256 均不变；不重建模型 |

原 72 项离线 PASS 保留为上轮证据；本轮未重复全量运行。历史 Foundation/Beta、parallel 物理抓取、装饰视觉、麦轮 B1 和动态遮挡物的验收仍见原报告，不改成新日期 PASS。缩减后的范围**不再自动执行 Mission02、40 cm 抓取、动态蓝块侧推、完整场景几何、历史 Safety 或多设备全回归**。50 cm 全观察/抓取可行性仍未证明。

### 保留的诊断失败与测试工具修正

1. 首次 GUI/GPU 方块检查实际完成，默认 fast shutdown 直接结束 Python，导致原工具 close 后报告没写出；退出 0，但报告链路记 PARTIAL，保留 run.log。
2. 仅为日志测试关闭 fast shutdown 后，物理检查和 close() 返回都成功，Python 退出阶段段错误 139。该次**整体 FAIL**，即使内部打印 PASS。未据此认定 GPU 启动失败或夹爪问题；最终工具恢复正式默认 fast shutdown，外层监督退出，之后三种模式均完整 PASS。
3. empty 原 harness 使用 task_step 跨 Reset，按现有安全设计触发 OperationCancelledError，报告保留 false。补测显式验证预期取消后检查 Reset 状态，不删除/放松安全断言。正式控制代码未改。

对旧黑屏、shader 编译等待没有确诊唯一根因；驱动/缓存变化、设备选择、临时状态仍只是可能因素。当前成功启动不能改写历史笔记本超时或宣称所有初始化故障已永久消除。

## 4. 复现入口与可视化

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python launch/mobile_manipulator_gui.py --scene experiment1_table50 \
  --camera-profile real_intrinsics --camera-preview \
  --device cuda:1 --render-gpu 1 --kit_args="--/renderer/multiGpu/enabled=false"
```

CPU Physics 调试只将 device 改为 cpu，渲染仍为 1。单 GPU 笔记本按 AGENTS 选择 cpu/0，未在本轮换机重验。完整命令见 [COMMAND](../../COMMAND.md)，参数合并、日志和独立工具使用见 [启动指南](../design/ISAAC_GPU_RUNTIME_GUIDE.md)。

原始证据根：`generated/evidence/foundation_runtime_validation/`。

- `runtime_gui_gpu_supervised/`、`runtime_gui_cpu/`、`runtime_headless_gpu/`：最终独立工具 report.json/run.log/exit_code.txt。
- `runtime_gui_gpu/`、`runtime_gui_gpu_final/`：保留首次报告缺失与慢关闭 139，不覆盖。
- `empty/report.json`：控制分项实测与原 Reset 异常；`empty_reset/empty_reset.png`：实际主视口。
- `scene50_smoke/scene.png`、`rgb_startup.png`、`depth_startup_vis.png`、`depth_startup.npy`、相机 JSON：本轮唯一 50 cm 集成烟测；深度 NPY 保持原始米制值，PNG 为可视预览。已查看实际 PNG：主视口显示机器人/桌面/红蓝物体；home 位姿腕部 RGB 主要看到底盘，不代表目标观察位姿可行性。当前机器人材质偏白/画面较亮，本轮只确认可渲染及数据采集，不进行材质质量验收。
- `check_scene50.py` 和 check_robot.py 的 mission02 分支是缩减前准备的临时 harness，**NOT RUN**；保留但不作为通过证据，不新增对应正式专项工具。

本轮小型汇总与离线日志保存到 `docs/version_log/foundation_runtime_validation_20261207/`。完整终端/Kit 日志、截图、失败记录和临时 harness 保持 Git ignored，补充打包到 generated/archives；路径、大小、SHA256 见该目录 summary.json。归档同盘，不等于异机容灾。

## 5. Git 与基线范围

本轮在 control-v0.2-beta 完成一次启动配置/诊断/文档提交。本轮 tag 为 `foundation-pre-rl`，含义是**基于变更影响范围的 Foundation 收尾**：本轮启动自动验收 + 用户人工场景/抓取确认 + 未受影响的历史证据，绝非全功能当前版本自动重验。

保留 foundation-pre-rl-runtime-pending、v1.0.0 及所有历史标签。research/active-view-ppo 起初与 HEAD 同指 0b3fdcb，没有独立提交；提交后只做 fast-forward 到新基线，当前工作分支仍为 control-v0.2-beta，不 push。

本报告所属提交及 tag 可用 `git log -1 --format=fuller -- docs/version_log/FOUNDATION_PRE_RL_RUNTIME_VALIDATION.md`、`git rev-parse foundation-pre-rl^{commit}` 定位。提交后 receipt 记录真实 hash/tag/分支/状态，位于 ignored evidence 根目录，避免把提交自身 hash 循环写回同一提交。

## 6. 遗留限制与下一阶段边界

- 尚未证明 shader 等待/旧黑屏的唯一根因；慢关闭路径 139 已记录，正式默认 fast shutdown 保持。
- 本轮最小环境 CPU PASS 不等于机器人 CPU 全套验收；GPU0/多 GPU 渲染、单卡笔记本和双3090未重验。
- 安全接触后的退离、IK 拒绝体验、装饰连杆漏碰、一般自碰撞、50 cm 构型可行性等旧限制未修复。
- 当前抓取仍是仿真真值方案；不等于感知抓取。SB3 2.9.0 与 torch 2.7 的依赖限制仍在，未升级依赖。
- 本轮终点为 Foundation 收尾和研究分支基线更新；不开始 PPO、cuRobo 集成、B2 或运行核心拆分。
