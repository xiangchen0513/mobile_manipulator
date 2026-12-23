# Exp04 三层货架（`exp04_rack35`）20 任务 v0.1 场景构建、客观分级与 18 幕物理初步验证报告

- **日期**：2026-12-17
- **执行环境**：双 RTX 3070 Ti 服务器（`--device cuda:1 --render-gpu 1 --kit_args="--/renderer/multiGpu/enabled=false"`），单 Isaac Sim 4.5 实例，统一执行器版本 `v2_direct_transit`
- **研究边界合规核查**：仿真为主、理想底盘定位（`IdealSimBasePoseProvider`）、在线零动态 3D 真值泄漏、封存测试集 `H1–H4` 零接触、`../CarNav` 零修改、旧版 `exp03c/exp03d` 入口与场景完全保留、未执行 Git 提交
- **原始数据与高画质图表目录**：
  - 20 任务高画质分级与拼图：[v01_quality_grade_exp04_rack35](../../../../generated/experiments/exp04_rack_dev/v01_quality_grade_exp04_rack35/)（含 [grading_table.csv](../../../../generated/experiments/exp04_rack_dev/v01_quality_grade_exp04_rack35/grading_table.csv)、[grading_summary.json](../../../../generated/experiments/exp04_rack_dev/v01_quality_grade_exp04_rack35/grading_summary.json)、[overview_3p_montage.png](../../../../generated/experiments/exp04_rack_dev/v01_quality_grade_exp04_rack35/overview_3p_montage.png)、[first_frame_wrist_montage.png](../../../../generated/experiments/exp04_rack_dev/v01_quality_grade_exp04_rack35/first_frame_wrist_montage.png)、[topdown_layouts.png](../../../../generated/experiments/exp04_rack_dev/v01_quality_grade_exp04_rack35/topdown_layouts.png)、[pair_17_18_verification.png](../../../../generated/experiments/exp04_rack_dev/v01_quality_grade_exp04_rack35/pair_17_18_verification.png)）
  - 18 幕物理初步验证产物：[20261217_pilot6_exp04_rack35_oracle](../../../../generated/experiments/exp04_rack_dev/20261217_pilot6_exp04_rack35_oracle/)（含 [paired_matrix.csv](../../../../generated/experiments/exp04_rack_dev/20261217_pilot6_exp04_rack35_oracle/paired_matrix.csv)、[summary.json](../../../../generated/experiments/exp04_rack_dev/20261217_pilot6_exp04_rack35_oracle/summary.json)、[ch3_step_candidates.jsonl](../../../../generated/experiments/exp04_rack_dev/20261217_pilot6_exp04_rack35_oracle/ch3_step_candidates.jsonl)）
- **新增/改动核心源码**：
  - 20 任务与解耦资产槽位：[rack_dev_scenarios.py](../../../../mobile_manipulator/tasks/rack_dev_scenarios.py)（含 `AssetSlotCatalog`，支持后续无痛替换 YCB 扫描资产）
  - `q_cur -> q_transit` 无碰直连 + 全决策步候选记录 + 唯一 ID：[mobile_baselines.py](../../../../mobile_manipulator/tasks/mobile_baselines.py)
  - 远距底盘斜视视点安全回退：`canonical_fallback`（净空 `≥10 mm`）in [mobile_active_actions.py](../../../../mobile_manipulator/tasks/mobile_active_actions.py)
  - 独立分级/GUI预览/基线验证入口：[grade_rack_dev_scenarios.py](../../../../launch/experiments/exp04_rack_dev/grade_rack_dev_scenarios.py)、[preview_rack_dev_gui.py](../../../../launch/experiments/exp04_rack_dev/preview_rack_dev_gui.py)、[run_exp04_rack_dev_baselines.py](../../../../launch/experiments/exp04_rack_dev/run_exp04_rack_dev_baselines.py)
  - 纯 CPU 单测：[test_exp04_runner_and_scenarios.py](../../../../tests/scenes/test_exp04_runner_and_scenarios.py)（3/3 PASS）与历史 [test_m2d5_fixes.py](../../../../tests/scenes/test_m2d5_fixes.py)（5/5 PASS）

---

## 一、相对《货架开发任务_v0.1.md》的物理/运动学实测修正

依据真实 xArm6 运动学、平行夹爪外包络（全张开 `151.9 mm`，单侧指厚 `31.93 mm`）、RealSense D435 视场及 USD 碰撞模型，对初版设计草案做了 5 项必要工程修正（均不针对任何算法胜负调参，保留简单与规则可高效解决的任务）：

1. **Group 1（`01A–01D` 纵深限制，`bottle`）**：若在正视 `SV_front_mid` 前放挡板遮挡目标 50%，挡板边缘会侵入夹爪 `151.9 mm` 外包络导致全站位 0 解；修正为四任务统一 `base=(0.24, 0, 0)` + 统一 `init_view='SV_left_oblique'`（零首视点混杂），浅/深层分别置于 `d=16/27 cm`，`01B/01D` 放置同一 `barrier_tall=(0.95, +0.120)`，同时在 `resolve_safe_viewpoints` 增加 `canonical_fallback`（`≥10 mm` 净空检验）避免远距底盘丢失左右斜视点。
2. **Group 2（`02A–02D` 横向站位限制，`can`）**：`SV_front_mid` 水平视场在 `d=18 cm` 仅覆盖 `y ∈ [-0.13, +0.20] m`，而空架 `y=+0.28 m` 仍有 `N_fix=5`；修正为四任务统一 `base=(0.32, 0, 0)` + `init_view='SV_right_oblique'`（零首视点混杂、纯真实日常物体 `box` 遮挡无挡板），`02C/02D` 置于 `y=+0.38 m` 贴近左侧壁（`N_fix=0, N_oth=4`）。
3. **Group 3（`03A–03D` 夹指通道限制，`box` yaw=15°）**：平行夹爪单侧指厚 `31.93 mm` + 预开口单侧余量 `11 mm` + `L3` 净空 `5 mm` = **`47.9 mm`** 物理硬下界，`4.0 cm` 对称间隙在全站位严格 `0/40` 不可行；修正窄间隙为 **`5.2 cm`**（宽间隙 `10.0 cm`，全用真实 `bottle_slim / can` 邻物无挡板），`03B/03D` 保持物体完全不变、仅切斜视 `SV_left_oblique`（表中显式标注 `changed_init_view_vs_group_a=True`）。
4. **Group 4（`04A–04D` 持物抽出限制，`bottle`）**：采用真实前门 `box_tall + can_wide`（`x=0.98`，无挡板）；`04A/04B` 对齐门洞（`N_fix=3`），`04C/04D` 门洞整体左偏 `+5.5 cm` 令原位直出在 `shelf_extract_seg4` 真实受阻（`N_fix=0, extF=1`），侧移至 `(0.32, +0.22)` 斜入斜出可达（`N_oth=3`）。
5. **17/18 配对（斜向阴影锥）与 20 号零像素恢复**：正视挡板后的盲区与已阻塞走廊高度重叠；改用 `SV_left_oblique` 斜向阴影锥，18 号在挡板斜后方放入 `can=(1.04, +0.030)`（净距 `10 mm`）；20 号由高水瓶改用较矮 `can`（`10.8 cm`）以实现真 `0 / 9908 px` 纯遮挡（非零分母）。

---

## 二、20 任务高画质实机客观难度分级总表

全部 20 任务在 `exp04_rack35` 上通过：**防重叠与边界 `20/20`**、**初始视点安全 `20/20`（最小净空 `44.5–178.7 mm`）**、**35 步 PhysX 静置漂移全部 `0.00 mm`**。

| 编号 | 场景 ID | 目标 | 初始视角 | 挡板 | 改首视角 | 原始 / 无遮挡 px | 真实可见比 `V` | 有效深度点 | 走廊未知比 | `N_fix` | `N_oth` (站位数) | 抽出失败 | 操作分级 | 主要受限原因 |
| :--- | :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :--- | :--- |
| `01A` | `R01A_g1_depth_shallow_clear` | bottle | `left_oblique` | 否 | 否 | 10940 / 10940 | 1.000 | 10940 | 0.327 | 6 | 6 (11b) | 0 | `fixed_easy` | `none_or_mild` |
| `01B` | `R01B_g1_depth_shallow_occ` | bottle | `left_oblique` | 是 | 否 | 2381 / 10940 | 0.218 | 2381 | 0.431 | 3 | 5 (7b) | 1 | `fixed_easy` | `none_or_mild` |
| `01C` | `R01C_g1_depth_deep_clear` | bottle | `left_oblique` | 否 | 否 | 8353 / 8353 | 1.000 | 8353 | 0.378 | 0 | 1 (5b) | 0 | `mobile_required` | `reach_or_lateral_kinematic_limit` |
| `01D` | `R01D_g1_depth_deep_occ` | bottle | `left_oblique` | 是 | 否 | 1517 / 8352 | 0.182 | 1517 | 0.636 | 0 | 1 (2b) | 0 | `mobile_required` | `reach_or_lateral_kinematic_limit` |
| `02A` | `R02A_g2_lateral_center_clear` | can | `right_oblique` | 否 | 否 | 10618 / 10618 | 1.000 | 10618 | 0.288 | 7 | 7 (11b) | 0 | `fixed_easy` | `none_or_mild` |
| `02B` | `R02B_g2_lateral_center_occ` | can | `right_oblique` | 否 | 否 | 6617 / 10619 | 0.623 | 6617 | 0.342 | 3 | 4 (11b) | 1 | `fixed_easy` | `none_or_mild` |
| `02C` | `R02C_g2_lateral_side_clear` | can | `right_oblique` | 否 | 否 | 5691 / 5691 | 1.000 | 5691 | 0.609 | 0 | 4 (6b) | 0 | `mobile_required` | `reach_or_lateral_kinematic_limit` |
| `02D` | `R02D_g2_lateral_side_occ` | can | `right_oblique` | 否 | 否 | 3833 / 5689 | 0.674 | 3833 | 0.664 | 0 | 4 (6b) | 0 | `mobile_required` | `reach_or_lateral_kinematic_limit` |
| `03A` | `R03A_g3_corridor_wide_clear` | box | `front_mid` | 否 | 否 | 24107 / 24107 | 1.000 | 24107 | 0.456 | 5 | 5 (9b) | 0 | `fixed_easy` | `none_or_mild` |
| `03B` | `R03B_g3_corridor_wide_oblique` | box | `left_oblique` | 否 | 是 | 14004 / 14942 | 0.937 | 14004 | 0.382 | 5 | 5 (9b) | 0 | `fixed_easy` | `none_or_mild` |
| `03C` | `R03C_g3_corridor_tight_clear` | box | `front_mid` | 否 | 否 | 24107 / 24107 | 1.000 | 24107 | 0.477 | 2 | 3 (6b) | 0 | `fixed_tight` | `finger_approach_corridor_tight` |
| `03D` | `R03D_g3_corridor_tight_oblique` | box | `left_oblique` | 否 | 是 | 10100 / 14942 | 0.676 | 10100 | 0.396 | 2 | 3 (6b) | 0 | `fixed_tight` | `finger_approach_corridor_tight` |
| `04A` | `R04A_g4_extract_aligned_clear` | bottle | `front_mid` | 否 | 否 | 23153 / 23150 | 1.000 | 23153 | 0.387 | 3 | 3 (3b) | 0 | `fixed_easy` | `none_or_mild` |
| `04B` | `R04B_g4_extract_aligned_occ_corr` | bottle | `left_oblique` | 否 | 是 | 5193 / 11722 | 0.443 | 5193 | 0.460 | 3 | 3 (3b) | 0 | `fixed_easy` | `none_or_mild` |
| `04C` | `R04C_g4_extract_shifted_clear` | bottle | `front_mid` | 否 | 否 | 23153 / 23150 | 1.000 | 23153 | 0.394 | 0 | 3 (2b) | 1 | `mobile_required` | `held_object_extraction_blocked` |
| `04D` | `R04D_g4_extract_shifted_occ_corr` | bottle | `right_oblique` | 否 | 是 | 10269 / 11809 | 0.870 | 10269 | 0.362 | 0 | 3 (2b) | 1 | `mobile_required` | `held_object_extraction_blocked` |
| `17` | `R17_hidden_obs_empty` | bottle | `left_oblique` | 是 | 否 | 1893 / 12367 | 0.153 | 1893 | 0.524 | 1 | 3 (7b) | 0 | `fixed_tight` | `reach_or_lateral_kinematic_limit` |
| `18` | `R18_hidden_obs_can` | bottle | `left_oblique` | 是 | 否 | 1893 / 12367 | 0.153 | 1893 | 0.524 | 1 | 2 (5b) | 0 | `fixed_tight` | `reach_or_lateral_kinematic_limit` |
| `19` | `R19_neg_corridor_blocked` | bottle | `front_high` | 是 | 否 | 8574 / 15202 | 0.564 | 8574 | 0.527 | 0 | 0 (0b) | 0 | `search_miss` | `reach_or_lateral_kinematic_limit` |
| `20` | `R20_zero_px_recovery` | can | `left_oblique` | 是 | 否 | 0 / 9908 | 0.000 | 0 | — | 2 | 5 (7b) | 0 | `fixed_tight` | `reach_or_lateral_kinematic_limit` |

- **17/18 初始视觉一致性专项核验（高画质复测）**：首帧 `bottle` 原始像素严格一致（`1893 vs 1893 px`），掩膜 `IoU = 1.0000`，有效深度 `MAE = 0.000 mm`，全图 RGB `MAE = 1.137 / 255`，隐藏 `can` 在首帧原始像素严格为 `0 px`；切换补观视点 `SV_front_mid` 清晰显露 `21,530 px`（`SV_right_oblique` 为 `12,070 px`）。

---

## 三、6 个代表性任务 × 3 基线 = 18 幕物理初步验证结果

测试集合：`01A、01B、01C、01D、17、18` × `B3_FixedBase_Adaptive`、`B4b_Staged_2Moves`、`B5_Joint_Greedy`（均使用 `OracleSegmenter(100px)` 与同一执行器 `v2_direct_transit`）。

### 3.1 策略汇总与共同成功子集对照

| 策略 | 成功率 (主任务) | 物理碰撞 | 邻物最大漂移 | 过渡模式 (`direct / nearHome / fallback`) | 全量均值 (`v / m / arm / cost / sim_s / plan`) | 共同成功 4 任务均值 (`01A,01B,17,18`) |
| :--- | :---: | :---: | ---: | :---: | :--- | :--- |
| `B3_FixedBase_Adaptive` | **4 / 6** (`66.7%`) | `0` | `0.0 mm` | `4 / 0 / 0` | `1.83v / 0.0m / 8.94rad / 3.18 / 19.2s / 29.3次` | `1.25v / 0.0m / 9.81rad / 2.72 / 23.8s` |
| `B4b_Staged_2Moves` | **6 / 6** (`100.0%`) | `0` | `0.0 mm` | `6 / 0 / 0` | `2.00v / 0.5m / 13.77rad / 4.13 / 31.8s / 40.0次` | `1.25v / 0.0m / 9.81rad / 2.72 / 23.8s` |
| `B5_Joint_Greedy` | **6 / 6** (`100.0%`) | `0` | `0.0 mm` | `5 / 1 / 0` | `1.33v / 0.5m / 11.52rad / 3.12 / 27.7s / 29.3次` | `1.00v / 0.0m / 8.81rad / 2.32 / 22.2s` |

### 3.2 18 幕逐幕明细

| 任务 | 策略 | 结果 / 失败大类 | `v / m` | 平移(m) | 臂程(rad) | 综合代价 | 规划(次/ms) | 中心/宽误差(mm) | 离线GT | 抽出净空(mm) | 过渡模式(净空mm) | 动作序列摘要 |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :--- |
| `01A` | `B3` | `PASS` | `1/0` | 0.00 | 9.05 | 2.36 | 16 / 3324 | 1.15 / 0.95 | `True` | +41.2 | `direct (178.2)` | `V(left) -> G(rk3)` |
| `01A` | `B4b` | `PASS` | `1/0` | 0.00 | 9.05 | 2.36 | 16 / 3143 | 1.15 / 0.95 | `True` | +41.2 | `direct (178.2)` | `V(left) -> G(rk3)` |
| `01A` | `B5` | `PASS` | `1/0` | 0.00 | 9.05 | 2.36 | 16 / 3200 | 1.15 / 0.95 | `True` | +41.2 | `direct (178.2)` | `V(left) -> G(rk3)` |
| `01B` | `B3` | `PASS` | `2/0` | 0.00 | 12.76 | 3.91 | 32 / 6855 | 0.60 / 2.90 | `True` | +39.7 | `direct (178.7)` | `V(left) -> V(right) -> G(rk3)` |
| `01B` | `B4b` | `PASS` | `2/0` | 0.00 | 12.76 | 3.91 | 32 / 7250 | 0.60 / 2.90 | `True` | +39.7 | `direct (178.7)` | `V(left) -> V(right) -> G(rk3)` |
| `01B` | `B5` | `PASS` | `1/0` | 0.00 | 8.75 | 2.31 | 16 / 3945 | **11.69 / 25.66** | **`False`** | **+16.4** | `direct (157.5)` | `V(left) -> G(rk1)` |
| `01C` | `B3` | `FAIL (budget_exhausted)` | `3/0` | 0.00 | 7.36 | 4.10 | 48 / 1719 | 0.69 / 1.65 | — | — | — | `V(left) -> V(low) -> V(high)`（全 L2 不可达） |
| `01C` | `B4b` | `PASS` | `3/1` | 0.06 | 19.07 | 5.99 | 64 / 4630 | 0.60 / 1.88 | `True` | +41.0 | `direct (66.2)` | `V(left) -> V(low) -> B(0.31,0) -> V(low) -> G` |
| `01C` | `B5` | `PASS` | `2/1` | 0.06 | 15.66 | **4.48** | 48 / 3827 | 0.71 / 1.71 | `True` | +41.2 | `direct (66.2)` | `V(left) -> B(0.31,0) -> V(low) -> G`（`-25.2%`） |
| `01D` | `B3` | `FAIL (budget_exhausted)` | `3/0` | 0.00 | 7.06 | 4.06 | 48 / 1418 | 1.77 / 4.99 | — | — | — | `V(left) -> V(high) -> V(low)`（全 L2 不可达） |
| `01D` | `B4b` | `PASS` | `4/2` | 0.12 | 24.32 | 7.90 | 96 / 7951 | 0.73 / 1.70 | `True` | +42.2 | `direct (114.5)` | `V(left)->V(high)->B(0.31,0)->V(low)->B(0.31,-0.06)->V(right)->G` |
| `01D` | `B5` | `PASS` | `2/2` | 0.12 | 18.22 | **4.98** | 64 / 5289 | 1.06 / 3.58 | `True` | +39.5 | `nearHome` | `V(left)->B(0.31,0)->V(low)->B(0.31,-0.06)->G(noPV)`（`-36.9%`） |
| `17` | `B3/B4b/B5` | `PASS`（三者同轨） | `1/0` | 0.00 | 8.72 | 2.31 | 16 / ~3100 | 2.54 / **26.84** | **`False`** | +30.4 | `direct (77.1)` | `V(left) -> G(cand_06, p72.5/az-8, gz=0.637)` |
| `18` | `B3/B4b/B5` | `PASS`（三者同轨） | `1/0` | 0.00 | 8.72 | 2.31 | 16 / ~3125 | 2.54 / **26.84** | **`False`** | +30.4 | `direct (77.1)` | `V(left) -> G(cand_06, p72.5/az-8, gz=0.637)` |

### 3.3 工程机制审计
- **`v2_direct_transit` 无碰直连实测有效且安全**：16 次实际抓取中 **`15/16` 触发 `direct_to_transit`**（实测路径净空 `66.2–178.7 mm`）、`1/16` 已在 `q_home` 附近、`0/16` 需回退 `q_home`，全程 **0 物理碰撞、0.0 mm 邻物漂移**；单视角简单任务臂程从历史 `~11.5–12.5 rad` 降至 `8.7–9.05 rad`。
- **数据记录与断点唯一性审计**：`unique_episode_uids = 18/18`、`unique_record_uids = 592/592`、`pre_plan_features` 完整覆盖 `592/592`、中间决策步候选占 `304/592 (51.4%)`、未执行候选空标签校验 `576/576 (100%)`。

---

## 四、实机暴露的核心问题与根因剖析

本轮初步物理验证清晰暴露了 **4 项极具研究与工程价值的现象**，比单纯刷高成功率更有信息量：

### 问题 1（场景机制）：任务 17 / 18 的隐藏障碍被“高位瓶颈抓”直接越过，未产生预期行为分歧
- **现象**：任务 `17`（无隐藏罐头）与 `18`（挡板斜后方有隐藏罐头）上，`B3 / B4b / B5` 三个策略全部在首帧（仅露瓶颈 `1892 px`）立即停观，并执行完全相同的 `cand_06`（`p=72.5°, az=-8°, gz=0.637 m`），在 `18` 号任务上竟然 **0 碰撞、0.0 mm 漂移**完整抽出水瓶。
- **物理根因**：目标 `bottle` 总高 `16.5 cm`，上层抓取点 `gz = 0.637 m` 位于瓶肩/瓶颈处，**高于**隐藏 `can` 顶面（`0.50 + 0.108 = 0.608 m`），且 `az = -8°` 略偏 `-Y` 侧擦过；首帧相机从高斜位看过去，瓶肩上方本就是已知空闲空间（`cand_06` 的 `corridor_unknown_ratio = 0.133`），所以单视角盲抓恰好从隐藏罐头头顶飞越。
- **改进建议（v0.2）**：若希望 `17 / 18` 配对真正检验“不补观就会撞击隐藏障碍或必须绕行”的隐藏风险分化，应将隐藏障碍替换为高度覆盖抓持/抽出高度的真实物体（如 `bottle_slim` `17.0 cm` 或 `box_tall` `13.5 cm`），或改用较矮目标物（如 `can` / `box`，`gz ≈ 0.56 m`），并在调整后做离线 GT 核验确保初始站位首帧盲抓候选在 `18` 上 100% 与隐藏障碍相交而在 `17` 上无碰。

### 问题 2（感知与决策耦合）：带瓶肩水瓶局部遮挡引发严重宽度低估，在线停观门槛过松
- **现象**：在 `01B`（`V=0.218`）和 `17/18`（`V=0.153`）首帧中，水瓶仅露出瓶盖/窄瓶颈，单帧点云拟合将水瓶宽度严重低估 `25.7–26.8 mm`（预开口收窄至 `56.4–57.1 mm < 58 mm` 真瓶身宽，`selected_offline_gt_ok = False`）。
  - 在 `17/18` 上，在线感知**已经正确标出 `obs_geometry_uncertain = True`**，但 [is_high_confidence_grasp](../../../../mobile_manipulator/tasks/mobile_baselines.py#L127-L141) 并未将其作为硬门槛（仅在代理分里扣 `0.14`），导致 `B3 / B4b / B5` 全部高估置信度而提前盲抓；
  - 在 `01B` 上，`B3 / B4b` 因 `contact_bilateral_vis = 0.222 < 0.45` 触发了第 2 视角补观（误差骤降至 `cErr=0.6 mm / wErr=2.9 mm`、抽出净空 `+39.7 mm`、`offline_gt_ok=True`），而 `B5_Joint_Greedy` 缺乏双侧可见性/几何不确定度硬门控，在首帧直接冒险抓取（`cErr=11.7 mm / wErr=25.7 mm`、抽出净空跌至 `+16.4 mm`）。
- **研究启示**：这正是**主动感知不确定度校准**和**带几何先验/异形物体局部可见性建模**的核心痛点——复合几何物体（如带瓶肩水瓶及未来 YCB 日用品）仅凭局部可见点云做简单圆柱/OBB 拟合时，表观“接触面可见”会产生强烈假自信，需要从表征层和决策层共同解决。

### 问题 3（Group 1 行为分化验证成功，但同时暴露 `B5` 小步移动后免复观边界）
- `01A → 01B → 01C → 01D` 完整验证了四象限设计的区分力：
  - `01A`（简）：三策略同为 `1 视 0 移, cost=2.36`，保留了简单规则的高效基线；
  - `01C`（深层无障）：`B3` 安全拒止（`16/16` L2 拒）；`B5` 跳过原位无效补观先移动再观察，相对 `B4b` 降本 **`-25.2%`**；
  - `01D`（深层+遮挡）：自然触发**两步连续底盘重定位**（`0.24 -> 0.31 -> (0.31, -0.06)`），`B5` 相对 `B4b` 降本 **`-36.9%`**；同时 `B5` 在第 2 次仅 `6 cm` 横移后直接复用已有融合图抓取（`grasped_without_post_move_view = True`），说明后续扩展基线时应同步纳入 `B5b_Joint_Greedy_ReqPostView` 量化“小幅微调站位后是否必须重观察”的边界。

### 问题 4（次要细节）
- `03B`（`V=0.937`）与 `04D`（`V=0.870`）遮挡偏轻；若需拉大 `04C/04D` 视觉差异，可将 `04C/04D` 前门左右物体（`box_tall` 与 `can_wide`）互换。
- `ch3_step_candidates.jsonl` 为控制在线运行耗时，目前仅对每步执行候选和 Top-1 填充 `offline_gt_ok`（其余未选记录为 `None`）；正式用于 Ch.3 规划前排序训练/评测前，可加一段纯 CPU 离线批处理脚本，对落盘候选补齐全部 `offline_gt_ok`（不增加任何仿真开销），且确保后续去重签名 `dedup_sig` 绝不使用规划后可行数。

---

## 五、下一步建议与待确认取舍

1. **场景 v0.2 快速修订（推荐先做再扩全量基线）**：
   - 升级任务 `17 / 18`（调高隐藏障碍或改用较矮目标，确保首帧盲抓在 `18` 上真实与隐藏障碍碰撞/受阻，而补观可发现并安全解决）；
   - 可选微调 `04C/04D` 左右前门互换以加强 `04D` 视觉遮挡；
   - 完成后快速单测并重拍 `17/18/04C/04D` 复核。
2. **扩展验证范围**：
   - 先在未测的 `G2 / G3 / G4 / 19 / 20`（尤其是 `02C, 02D, 03C, 03D, 04C, 04D, 19, 20`）上跑 `B3 / B4b / B5 / B5b / B6`，完整摸清全部 20 个开发场景在现有强规则基线下的真实表现、失败分布（缺观测 vs 缺候选 vs 规划拒止 vs 策略失误 vs 物理失败）与共同成功子集开销；
   - 基于全 20 任务暴露出的真实难点（例如局部遮挡宽度低估与盲抓风险、夹指窄通道视角选择、持物抽出偏置与两步移动协同、隐藏障碍风险权衡），再与 Codex 共同评审下一阶段算法研究重点。
