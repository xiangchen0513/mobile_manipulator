# Exp04 第六部分：可复现随机货架开发场景（v0.1）生成与验收报告

- **日期**：2026-12-17
- **场景定位声明**：本批随机场景属于**开发诊断集（`dataset_split='dev_random_v01'`）**，独立于完全冻结的 Exp04 v0.1 20 个手工配对任务，**绝不作为最终独立测试集**；封存测试集 `H1–H4` 全程未触碰。
- **公平性声明**：生成器 [randomized_shelf_scenarios.py](../../../../mobile_manipulator/tasks/randomized_shelf_scenarios.py) 仅依据**事前纯几何与首视点视锥合法性**剔除非法样本（物体不重叠、不穿透货架边界、初始腕部视点无碰 IK、目标中心落入 640×480 视野安全区），**严禁依据 B5 / B3 或任何策略输赢筛选保留场景**，自然保留简单、中等、困难及预算内可能无解的任务分布。

---

## 1. 生成配置、资产版本与可复现清单

已归档两份可复现 JSON 场景清单（同随机种子 `seed=20261217`，资产校验签名 `789bde223bcb`）：

| 清单文件 | 场景类型 | 目标池 / 邻物池 | 生成 / 尝试数 | 离线剔除原因统计 | Isaac 实机物理/首帧验收 |
|---|---|---|---:|---|---|
| [random_shelf_dev_v01_mixed36.json](../../../../mobile_manipulator/tasks/random_shelf_dev_v01_mixed36.json) | `exp04_rack35_mixed`（内置 + YCB 共存） | 15 目标 / 20 邻物 | **36 / 69** | `target_out_of_fov`: 25<br>`neighbor_placement_crowded`: 7 | **已完成全部 36 场景静置与双视角拼图** |
| [random_shelf_dev_v01_ycb36.json](../../../../mobile_manipulator/tasks/random_shelf_dev_v01_ycb36.json) | `exp04_rack35_ycb`（纯 YCB 12 资产） | 9 目标 / 12 邻物 | **36 / 59** | `target_out_of_fov`: 14<br>`neighbor_placement_crowded`: 8 | 已序列化可随时复现加载 |

### 1.1 随机化参数区间（`RandomShelfGenConfig`）
- **目标纵深 / 横向 / 水平朝向**：`depth ∈ [0.10, 0.27] m`，`y ∈ [-0.34, +0.34] m`，`yaw ∈ [-75°, +75°]`
- **邻物数量与几何安全间距**：`num_neighbors ∈ [1, 4]`（按 35% 前遮挡/门洞 + 35% 两侧夹道 + 30% 全局杂物混合采样），`min_object_gap = 18 mm`，`wall_margin = 25 mm`，`front_edge_margin = 35 mm`，`ceiling_margin = 25 mm`
- **初始底盘站位与首视点**：`base_x ∈ [0.24, 0.40] m`，`base_y ∈ [-0.12, +0.12] m`，`base_yaw ∈ [-8°, +8°]`，首视点均匀采样自 `('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique')`
- **数据隔离元数据键（仅离线使用，严禁传入在线策略）**：每条场景均附带 `instance_split_key`（按目标实例隔离）、`layout_family`（按疏密/遮挡/门洞布局家族隔离）与 `seed_group`（按随机种子组隔离）。

---

## 2. 36 场景混合开发集（`v01_mixed36_seed20261217`）Isaac Sim 物理与观测验收

运行入口：[generate_and_verify_random_dev_scenarios.py](../../../../launch/experiments/exp04_ycb_assets/generate_and_verify_random_dev_scenarios.py)（45 步 120 Hz PhysX 静置 + `quality` 质量模式第三人称与腕部首帧渲染，总耗时 2 分 36 秒；原始产物位于 `generated/experiments/exp04_random_dev/v01_mixed36_seed20261217/`，拼图预览见 [第三人称](../../../../generated/experiments/exp04_random_dev/v01_mixed36_seed20261217/montage_random_3p.png)和[腕部首帧](../../../../generated/experiments/exp04_random_dev/v01_mixed36_seed20261217/montage_random_wrist.png)）。

| 验收指标 | 实测结果 | 说明 |
|---|---|---|
| 目标覆盖度 | **15/15 全部目标实例覆盖** | 6 类内置目标 + 9 类 YCB 目标各占 1–4 场景 |
| 布局家族分布 | **7 类布局家族自然分布** | `rand_dense_occ`(12), `rand_mid_occ`(6), `rand_sparse_occ`(6), `rand_dense_open`(4), `rand_mid_open`(3), `rand_sparse_open`(3), `rand_dense_gate`(2) |
| 场景最小邻物间距 | `18.2 / 32.6 / 428.2 mm`（最小/中位/最大） | 零穿模、零重叠 |
| 首帧腕部可见性 | **36/36（100%）≥ 100 px，0 盲帧** | 目标原始像素 `4,321 / 14,559 / 75,127 px`（最小/中位/最大），有效深度点 100% 匹配 |
| 45 步静置稳定性 | **28/36 漂移 ≤ 6.0 mm**（零倾倒） | 其余 8 例漂移均为 `7.77–7.80 mm`，且 **8/8 全部对应含 `003_cracker_box` 的场景**（该原始扫描纸盒底部封盖存在真实 2.5 mm 微凸，静置后自然微倾约 7.8 mm，非穿模或不稳定；所有非 `003_cracker_box` 物体最大漂移 `≤ 2.45 mm`） |

---

## 3. 代表性闭环物理抽测（6 场景 × `B5_Joint_Greedy` + `N0_clean`）

为验证随机开发集上的端到端闭环可运行性与真实难度分布，在无任何策略定制的前提下，抽样 6 个覆盖内置/YCB 与稀疏/密集/遮挡/门洞家族的场景（`#02, #05, #12, #14, #18, #28`）运行 `B5_Joint_Greedy`（原始产物：`generated/experiments/exp04_random_dev/v01_mixed36_b5_sample6/`，耗时 3 分 06 秒）：

| 编号与场景 | 布局家族 | 目标纵深 / Y / 偏航 | `B5` 物理结果（阶段/原因） | 视点 / 移动 | `cE / wE` (mm) | 规划命中率 | 邻物漂移 / 碰撞 | `v2` 几何评估 |
|---|---|---|---|---|---:|---:|---|---|
| `#02 box` | `rand_sparse_occ` | 21.3cm / -16.5cm / +6° | **FAIL** `L7`: `obstacle_disturbed(49.0mm)` | 1v / 0m | 3.80 / 3.48 | 0.312 | **49.0 mm / Col=True** | **`False`（准确预警）** |
| `#05 can` | `rand_dense_gate` | 20.6cm / +6.4cm / +53° | **FAIL** `no_feasible_grasp` | 4v / 2m | 0.47 / 1.91 | 0.000 | 4.8 mm / False | `None` |
| `#12 008_pudding` | `rand_sparse_open` | 21.0cm / +2.6cm / -28° | **FAIL** `no_feasible_grasp` | 4v / 2m | 4.35 / 0.04 | 0.000 | 0.6 mm / False | `None` |
| `#14 009_gelatin` | `rand_dense_occ` | 26.9cm / -7.2cm / +56° | **FAIL** `no_feasible_grasp` | 4v / 2m | 0.84 / 3.23 | 0.000 | 0.0 mm / False | `None` |
| `#18 009_gelatin` | `rand_sparse_open` | 23.2cm / +32.9cm / -38° | **FAIL** `no_feasible_grasp` | 4v / 2m | 2.57 / 4.53 | 0.000 | 0.0 mm / False | `None` |
| `#28 bottle` | `rand_dense_occ` | 13.2cm / -5.4cm / +71° | **PASS**（完整出架 2s 悬停） | 1v / 0m | 1.17 / 4.00 | 0.688 | 0.0 mm / False | `True` |

### 关键诊断结论
1. **无偏随机化直接打破手工 20 任务的 `B5 = 18/18` 天花板**：即使在理想感知（`N0_clean`）且拟合极高精度（均值 `cE = 2.20 mm, wE = 2.87 mm`）下，`B5` 在 6 个无偏随机场景上即降至 **1/6（16.7%）**，暴露出三类在手工配对场景中被掩盖的真实系统瓶颈：
   - **大偏航角盒体与受限方位角候选缺口**（`#12 yaw=-28°`、`#14 yaw=+56°`、`#18 yaw=-38°`）：在线候选器偏航/接近角覆盖不足；
   - **大横向偏移（`#18 y=+32.9 cm`）与当前离散底盘候选站位范围受限**：底盘未充分侧移至货架边缘对准目标；
   - **杂乱持物抽出时的真实邻物碰撞**（`#02` 推出碰撞 YCB 咖啡罐致 `49.0 mm` 位移，同时验证了新版 `v2` 离线复合几何评估器成功预警 `v2=False`）。
2. **保留简单任务与连续难度谱**：浅层单瓶 `#28` 在 3 邻物杂乱下仍可由 `B5` 一视零移高效通过，说明该随机开发集自然涵盖“规则即可高效解决”到“当前系统存在真实规划/决策缺口”的完整谱系。
