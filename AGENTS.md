# AGENTS.md

本文件定义 `mobile_manipulator` 硕士课题仿真与强化学习工程的长期协作规则（精简科研版）。新会话开始时，请先阅读 [docs/research/PLATFORM_PROGRESS.md](docs/research/PLATFORM_PROGRESS.md) 对齐当前里程碑与最新决策。

**研究问题回顾**：新会话先看[核心研究问题清单](docs/research/RESEARCH_QUESTIONS.md)的「当前焦点」。设计场景、选方法或扩大训练前，选出本轮要回答的 1–3 个问题，说明对照与判断依据。阶段复盘时检查成功率、安全、耗时长尾、无效往返和抓取条件退化，按证据更新相关条目，未测项保留为待验证。清单中的备选方案和阈值建议不视为已定要求，无需每轮重排论文章节。

---

## 1. 仓库权限与课题边界

- **允许修改**：`~/isaac/projects/mobile_manipulator`（Isaac Sim / Isaac Lab 仿真与学习工程）。
- **只读参考**：`~/isaac/projects/CarNav`（实车 ROS 2 工程，含 MID360、IMU + Cartographer、Nav2、D435、xArm、NUC 部署）。未经用户明确授权不得修改 `CarNav`，不得建立隐式跨仓 import 依赖。
- **问题范围**：默认从“机器人已到达桌边/货架局部工作区，且初始帧至少可见目标局部”开始；聚焦局部遮挡下的主动感知、底盘局部重定位与构型优化抓取，不在仿真中重复搭建全局 SLAM/Nav2。

---

## 2. 科研效率优先与真实性底线

- **效率优先**：本项目服务于硕士课题，不是企业级商业软件。优先跑通清晰、可复现的研究闭环，**禁止**过度防御性编程、无意义的全量单元测试/历史 Beta 回归或反复重启 Isaac 刷 PASS 报告。能离线/静态验证的改动不启动 Isaac。
- **真实性红线**：严禁通过瞬移被抓物、把物体强行绑定（parent/fixed constraint）到夹爪、关闭重力或必要碰撞来制造假成功。训练期使用的合理代理加速（如 `fast_view_snap`、`geometry_eval`）必须明确标注，且关键结论必须通过完整物理轨迹验收（`full_physics`）。

---

## 3. 硬件与 Isaac Sim 运行硬规范

- **严禁双开 Isaac Sim**：启动前确认无残留 Isaac 进程。
- **长耗时任务启动前必须核验宿主机（笔记本 vs 服务器）**：在运行任何长时间测试、多幕仿真或训练前，必须先通过 `nvidia-smi` / 主机信息确认当前是个人笔记本（RTX 2060 6 GB）还是实验室服务器（双 3070 Ti / 双 3090），据此选定对应的 `--device` 与 `--render-gpu` 并评估耗时；若身处笔记本，**禁止**未经用户确认直接启动长耗时批量仿真或训练。
- **常见设备启动默认参数**（以实际 `nvidia-smi` 为准，不静默切换设备掩盖故障）：
  - **实验室 8 GB 服务器（双 RTX 3070 Ti，当前主力）**：`--device cuda:1 --render-gpu 1 --kit_args="--/renderer/multiGpu/enabled=false"`（GPU 1 承载显示，`cuda:0` 曾出现 Vulkan swapchain 崩溃）。
  - **实验室 24 GB 服务器（双 RTX 3090）**：默认 `--device cuda:0`（换机时核对显示输出）。
  - **个人笔记本（RTX 2060 6 GB）**：`--device cpu`（CPU Physics + GPU 渲染）。
- **实车算力与定位约束**：机载端为无独显 Intel NUC（规避 `MinkowskiEngine`/重型 3D CNN）；底盘使用 **IMU + Cartographer** 定位（不开打滑麦轮里程计），仿真按需注入轻度位姿噪声（`±1.5 cm, ±1.5°`）。

---

## 4. 冻结的底层接口与 Foundation 保护

未经用户批准，不得改变以下公共动作语义及已冻结的 URDF/USD 物理基线：
- **Base**：`[vx, vy, wz]`（body frame，`m/s, m/s, rad/s`）
- **Arm**：`q_cmd[6]`（绝对关节角 `rad`，`xarm_joint1..6`；观察与抓取均须遵守前向肘上防线束缠绕软限位）
- **Gripper**：`g_cmd ∈ [0, 1]`（`0 = closed`，`1 = open`）

---

## 5. 代码、实验与文档管理规范

1. **核心复用模块**（`mobile_manipulator/`）：按底层能力组织（`perception/`、`tasks/`、`scene/`、`envs/`、`sim/`、`control/`），通用模块不反向依赖具体实验脚本；**不同研究阶段的 RL 环境必须分文件独立存放**，不破坏已归档里程碑。
2. **实验入口**（`launch/experiments/<exp_id>/`）：按实验编号建独立子目录；`COMMAND.md` 仅记录常用启动命令。
3. **原始运行产物**（`generated/experiments/<exp_id>/<YYYYMMDD_HHMMSS>_<tag>/`，Git 忽略）：存放模型权重 `.zip`、原始 `summary.json`、图表 `.png` 与日志。
4. **科研进度与实验结论**（`docs/research/`，Git 跟踪，默认中文）：
   - 总账：[docs/research/PLATFORM_PROGRESS.md](docs/research/PLATFORM_PROGRESS.md)（阶段推进后同步更新）；
   - 文献：[docs/research/literature/](docs/research/literature/)；
   - 结论：`docs/research/experiments/<exp_id>/<YYYYMMDD_HHMM>_<topic>.md`（按实验分目录、按时间排序，写清目的、配置、指标表、现象分析与原始产物路径）。
   - 底层硬件参考见 `docs/reference/`；历史 Codex 文档均已归档至 `docs/archive_legacy_codex/`，默认无需改动。

---

## 6. Git 安全与回复风格

- 未经用户明确要求，不执行 `git reset / restore / checkout . / clean / stash / commit / push / pull`。
- 默认使用简洁中文回复；修改或实验结束后简明列出改动文件、验证结果与下一步建议，不写冗长企业式验收八股文。
