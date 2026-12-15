# 移动机械臂主动感知与构型优化抓取 —— 课题平台推进总账

> **课题定位**：面向局部遮挡（桌边杂物 / 货架半封闭空间）的眼在手上移动机械臂（xArm6 + 平行夹爪 + 腕部 D435i + 平面移动底盘），以**三维耦合可抓取性（视觉置信度 × 运动学舒适度 × 无碰撞走廊）**为纽带，通过分层强化学习联合优化主动观察视点与底盘局部重定位。
>
> **核心硬约束**：单卡 8 GB 显存仿真训练（Isaac Lab / Isaac Sim）；实车无独显 Intel NUC 实时推理；底盘定位采用 **IMU + Cartographer**（关闭打滑严重的麦轮里程计）；初始假设为**部分可见（至少可见目标局部）**。

---

## 一、总里程碑进度表

| 里程碑 | 独立实验目录 (`exp_id`) | 核心目标与交付物 | 状态 | 对应实验结论文档 |
| :--- | :--- | :--- | :---: | :--- |
| **M0** | `exp01_stage1_fixed_base` | 固定底盘 50 cm 桌面 + 4 类遮挡 + 舒适肘上约束 + PPO 闭环与真物理验收 | **已完成 ✓** | [20261212_1210_ppo_4096_report.md](experiments/exp01_stage1_fixed_base/20261212_1210_ppo_4096_report.md) |
| **M1** | `exp02_rm4d_comfort_map` | 离线构建 xArm6 舒适约束扩展可操作度 **RM4D** 4D 逆可达图（支持 0°–90° 顶抓/侧抓）+ 50 cm 桌沿包络融合可视化 | **已完成 ✓** | [20261213_1422_xarm6_comfort_rm4d_report.md](experiments/exp02_rm4d_comfort_map/20261213_1422_xarm6_comfort_rm4d_report.md) |
| **M2** | `exp03_scene_a_perception_grasp` | 搭建**场景 A**（YCB 6–8 种常见刚体 + 多障碍/深桌位）+ 脱离颜色通用分割（去桌面 + 噪声掩膜）+ 轻量 **2.5D BEV 局部地图** + **纯几何 6-DoF 反跖抓取采样器** | **待启动（下一项）** | — |
| **M3** | `exp04_scene_a_mobile_rl` | 场景 A 下**底盘 + 连续相对视点 + 自主停机**分层协同 RL（RM4D 先验引导 + Asymmetric Actor-Critic + 降分辨率提速管线 + 真物理验收） | 待启动 | — |
| **M4** | `exp05_baselines_and_ablations` | 场景 A 同条件对比基线（被动直抓、Breyer 几何 NBV、RM4D+NBV 解耦）与消融矩阵（无先验 / 二值 RM4D / 舒适 RM4D / 固定底盘 / 无 $\Delta G$ 塑形） | 待启动 | — |
| **M5** | `exp06_scene_b_shelf_and_sim2real` | 升级**场景 B**（加装 30–35 cm 货架顶板，封死越顶并验证 6-DoF 侧抓协同）+ 实车 NUC（OpenVINO 轻量分割 + Cartographer 位姿）Sim-to-Real 闭环 | 待启动 | — |

---

## 二、仓库与实验文件管理规范

为保证科研迭代清晰、实验互不污染、结论随时可查，本仓库统一遵循以下 4 层隔离规范：

1. **核心可复用代码库**（`mobile_manipulator/`）：按底层能力分模块，不堆砌一次性实验逻辑
   - `perception/`：深度反投影、RANSAC 去桌面、2.5D BEV 多通道地图、遮挡阴影估计
   - `tasks/`：RM4D 运动学先验、纯几何 6-DoF 反跖抓取采样、三维耦合可抓取性评分、物理抓取执行器
   - `scene/`：基础桌面及各场景定义（保持老场景兼容，新场景独立模块如 `scene_a_clutter.py` / `scene_b_shelf.py`）
   - `envs/`：每个 RL 实验阶段拥有**独立环境文件**，不破坏已归档里程碑的复现性
2. **实验入口脚本**（`launch/experiments/<exp_id>/`）：按实验编号建独立子目录（保留 `launch/experiments/train_active_view_ppo.py` 等 M0 原入口不变）
3. **原始运行产物**（`generated/experiments/<exp_id>/<YYYYMMDD_HHMMSS>_<tag>/`，Git 忽略）：存放模型权重 `.zip`、原始 `summary.json`、自动生成图表 `.png` 与日志
4. **实验结论与汇报文档**（`docs/research/experiments/<exp_id>/<YYYYMMDD_HHMM>_<topic>.md`，Git 跟踪）：每次有效实验后沉淀一份精简 Markdown 结论（实验目的、配置、核心指标表、现象分析、原始产物路径），直接服务组会汇报与论文写作

---

## 三、平台当前状态与已确认设计决策

- **已验证能力（M0 + M1 完成）**：
  - **M0**：独立无 GUI 仿真闭环 `SimulationRuntime` + 快速视点切换 `snap_arm_q()` + 1.5 s 夹爪建力 + 严格肘上软限位；阶段一 PPO 4096 步（41 分钟）收敛至 97%，12 局真实 PhysX 验收 `100% (12/12)`、0 碰撞；
  - **M1**：纯 NumPy 向量化 `ComfortRM4D`（`mobile_manipulator/kinematics/rm4d.py`），24.5 s 构建 300 万样本 4D 图（4.63 MB 内存 / 0.74 MB 磁盘），支持 0°–90° 全角度舒适抓取（更新 `q5 ∈ [-65°, +150°]` 解锁水平侧抓），独立 IK 抽检 93.3%（28/30），32×32 BEV 单次 CPU 查询仅 **0.438 ms**，量化证明 50 cm 桌底前探可将 0° 顶抓舒适深度扩展 **+19 cm**。
- **关键架构共识（2026-12-13 锁定）**：
  1. **定位方式**：实车使用 IMU + Cartographer（不用麦轮里程计），仿真底盘位姿注入轻度高斯噪声（`±1.5 cm, ±1.5°`）并采用“停稳后拍摄”节拍即可平滑迁移；
  2. **冷启动假设**：聚焦局部遮挡主动感知与构型优化，假定初始停靠后**至少可见目标局部**（不混入全局 0 像素目标搜索课题）；
  3. **去颜色与泛化**：仿真训练采用实例语义掩膜 + 模拟分割噪声，桌面以上非目标点云统一视作障碍物；实车前端解耦接入轻量 OpenVINO 分割；
  4. **抓取自由度**：由 4-DoF 方块顶抓升级为基于融合点云的**纯几何 6-DoF 反跖采样**，与 RM4D 倾角索引 $\theta$ 原生对齐。

---

## 四、更新日志

- **2026-12-13（M1 完成）**：完成 M0 提交（`c88786b`）、旧 Codex 文档归档与 `AGENTS.md` 瘦身；完成 M1 `ComfortRM4D` 模块开发、300 万样本建图、独立 IK 一致性验证（28/30）、NUC 级 CPU 测速（0.438 ms/图）与论文级热图生成，报告归档至 [20261213_1422_xarm6_comfort_rm4d_report.md](experiments/exp02_rm4d_comfort_map/20261213_1422_xarm6_comfort_rm4d_report.md)。
- **2026-12-13（规划与建账）**：完成顶会文献调研消化与课题总路线锁定；归档完整文献综述至 [20261213_gemini_deep_research_survey.md](literature/20261213_gemini_deep_research_survey.md)；建立 `docs/research/` 进度总账与实验结论归档体系；归档 M0（`exp01_stage1_fixed_base`）第二轮正式训练报告。
- **2026-12-12**：完成 M0 第二轮 4096 步 PPO 训练与 12 局真物理验收（100% 成功、0 碰撞），验证严格肘上舒适约束并定位“矮障碍越顶”与“观察/抓取舒适区互斥”两大核心动机。
