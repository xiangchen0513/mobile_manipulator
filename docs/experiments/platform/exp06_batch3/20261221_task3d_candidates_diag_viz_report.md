# 任务 3D 实验报告：统一可复用抓取候选库、分层质量诊断与独立三维交互可视化工具

- **日期**：2026-12-21
- **任务归属**：第三批任务 3D（3D.1 抓姿本体与底盘站位解耦候选库 / 3D.2 九类独立抓取质量诊断指标及第二批物理归因 / 3D.3 零 Isaac Sim 依赖三维交互可视化工具）
- **核心代码**：
  - [grasp_candidate_store.py](../../../../mobile_manipulator/perception/grasp_candidate_store.py)
  - [grasp_diagnostics.py](../../../../mobile_manipulator/perception/grasp_diagnostics.py)
  - [grasp_scene_viewer_html.py](../../../../mobile_manipulator/viz/grasp_scene_viewer_html.py)
  - [analyze_task3d2_batch2_physx_diagnostics.py](../../../../launch/experiments/exp06_batch3/analyze_task3d2_batch2_physx_diagnostics.py)
  - [build_task3d_store_and_viz.py](../../../../launch/experiments/exp06_batch3/build_task3d_store_and_viz.py)
- **原始数据与可视化输出**：
  - 统一候选库：`generated/experiments/exp06_batch3/candidate_store/`（`manifest.json`, `candidates_intrinsic.jsonl` `25 MB`, `base_pose_evaluations.jsonl` `8.4 MB`, [store_build_summary.json](../../../../generated/experiments/exp06_batch3/candidate_store/store_build_summary.json)）
  - 3D.2 诊断归因数据：[task3d2_batch2_physx_diagnostics.json](../../../../generated/experiments/exp06_batch3/task3d/task3d2_batch2_physx_diagnostics.json)
  - 3D.3 独立交互可视化总索引：[index.html](../../../../generated/experiments/exp06_batch3/visualizations/index.html)

---

## 一、3D.1 统一可复用抓取候选库（`GraspCandidateStore`）

### 1. 解耦数据结构与八态分类规范

为直接支撑后续移动底盘站位 `(x, y, yaw)` 联合优化研究，[grasp_candidate_store.py](../../../../mobile_manipulator/perception/grasp_candidate_store.py) 将“抓姿自身本体信息”与“特定底盘站位评价”严格拆分为两份独立 JSONL：

- **`candidates_intrinsic.jsonl`**（`GraspCandidateIntrinsicRecord`）：唯一 `candidate_id`、来源方法/版本/参数/子分支、场景与观测帧列表、观测采集时底盘位姿、世界系与任务系抓姿（中心/接近轴/闭合轴/`3×3` 旋转矩阵）、原生分数与排名、夹宽/预开口/TCP/深度/回退/出架 X、夹爪约定、允许翻转分支 `allowed_flips`、本体状态 `intrinsic_status ∈ {feasible, intrinsic_geom_infeasible, obs_uncertain}`、离线探针隔离标志 `is_offline_probe`、在线与离线诊断字典。**绝不因单站位 IK 失败或路径受阻而删除候选**。
- **`base_pose_evaluations.jsonl`**（`BasePoseEvaluationRecord`）：以 `(candidate_id, base_pose_key, planner_name)` 为联合主键，显式记录全部 8 种状态：`intrinsic_geom_infeasible`、`obs_uncertain`、`base_ik_unreachable`、`base_path_blocked`、`unplanned`、`planned_ok`、`physx_pass`、`physx_fail`，以及关节裕度、翻转分支、净空、持物代理来源与物理结果详情。

### 2. 全量入库统计（`obs_replay_v1` `2v + 1v` 共 20 组观测，总计 `11,545` 候选）

| 方法 | 离线探针隔离 | 总入库候选 | 本体可行 (`feasible`) | 几何不可行 (`intrinsic_geom_infeasible`) | 观测不足 (`obs_uncertain`) | 当前站位 `base_ik_unreachable` | 当前站位 `base_path_blocked` | 预算外永久保留 (`unplanned`) | 当前站位 `planned_ok` (`K=16`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `centered_analytical` (A) | 否 | `100` | `84` | `16` | `0` | `34` | `0` | `20` | `30` |
| `offcenter_analytical` (C) | 否 | `308` | `256` | `52` | `0` | `86` | `7` | `96` | `67` |
| `vgn_orig_cal50` | 否 | `81` | `35` | `46` | `0` | `34` | `0` | `0` | `1` |
| `vgn_front_cone` | 否 | `50` | `17` | `33` | `0` | `3` | `1` | `0` | `13` |
| `graspgenx_moe` (`diff+obb`) | 否 | `5,000` | `2,140` | `2,858` | `2` | `293` | `11` | **`1,820`** | `16` |
| `vn_edgegrasp` | 否 | `3,000` | `1,791` | `1,209` | `0` | `291` | `13` | **`1,471`** | `16` |
| `edgegrasp_std` | 否 | `3,000` | `1,842` | `1,158` | `0` | `293` | `9` | **`1,522`** | `18` |
| `offline_mug_rim_probe` | **是** | `6` | `6` | `0` | `0` | `0` | `0` | `0` | `6` |
| **总计** | — | **`11,545`** | **`6,171`** | **`5,372`** | **`2`** | **`1,034`** | **`41`** | **`4,929`** | **`167`** |

> **关键资产价值**：统一候选库完整保留了 **`1,034` 条 `base_ik_unreachable`** 与 **`4,929` 条 `unplanned`**（全部通过冻结厚指本体碰撞审计），且随后已通过 [backfill_physx_to_store.py](../../../../launch/experiments/exp06_batch3/backfill_physx_to_store.py) 增量回填任务 3E 的 **12 条真实 120 Hz PhysX 物理评估记录**（`7` 条 `physx_pass`、其中 `5` 条零意外接触；`5` 条 `physx_fail`，总评估记录 `11,557` 条，覆盖全部 8 种状态）。后续底盘站位 `(x, y, yaw)` 优化及 RM4D / cuRobo 批量 IK 消融可直接复用该 JSONL 候选库，无需重跑任何神经网络推理。

---

## 二、3D.2 九类独立抓取质量诊断指标及对第二批真实 PhysX 的解释力分析

在不改变原有任何默认筛选逻辑、不设统一 `15 mm` 硬阈值的前提下，[grasp_diagnostics.py](../../../../mobile_manipulator/perception/grasp_diagnostics.py) 严格分列实现两套纯统计接口：`compute_online_grasp_diagnostics()`（仅消费 `UnifiedLocalEnvironment` 高分辨率观测点云与五态占据，**绝不将未观测背面视为自由**）与 `compute_offline_gt_grasp_diagnostics()`（仅用于事后真实网格归因），完整覆盖任务单全部 9 类指标（有效夹持深度、双侧指面潜在接触支撑、夹持区域点云覆盖、接触点与局部法向量对置夹角、指尖相对目标/地面/顶面位置、掌部净空、3D/XY 偏心程度、进近与闭合碰撞净空、夹持区未知空间比例）。

### 1. 14 幕第一/二批真实 120 Hz PhysX 试次的指标逐案核查

涵盖 **6 幕 VGN 失败案例**（`T1/T2/S2/S5/S6/S7`）、**3 幕解析 C 正例**（`S1/S3/S4`）与 **5 幕离线马克杯杯沿正例**（`S8` 及第一批 `C05–C08`，严格单列隔离）：

| 试次 | 来源 | 真实 PhysX | 离线有效夹深 (mm) | 离线水平偏心 `ecc_xy` (mm) | 离线对置法向角误差 (°) | 离线双侧支撑平衡度 | 在线有效夹深 (mm) | 在线夹腔未知比 | 在线双侧 Z 重叠 (mm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1_C02_C_off0087` | 解析 C | **PASS** | `45.9` | **`12.1`** | **`0.00°`** | **`1.000`** | `45.9` | `0.367` | `0.34` |
| `S3_C02_D01_detour` | 解析 C | **PASS** | `45.9` | **`12.1`** | **`0.00°`** | **`1.000`** | `45.9` | `0.367` | `0.34` |
| `S4_C04_C_off0035` | 解析 C | **PASS** | `50.7` | **`17.4`** | **`4.43°`** | **`0.944`** | `51.3` | `0.355` | `4.05` |
| `T1/T2_C01_VGN` (×2) | VGN 原版 | **FAIL** | `29.5` | `48.2` | `35.27°` | `0.211` | `29.3` | `0.020` | `15.25` |
| `S2_C02_VGNfc` | VGN 前向锥 | **FAIL** | **`33.1`** | `42.8` | `38.18°` | `0.471` | `31.0` | `0.045` | `19.60` |
| `S5_C04_VGNfc` | VGN 前向锥 | **FAIL** | `23.2` | `64.6` | `37.97°` | `0.969` | `23.3` | `0.008` | `24.90` |
| `S6/S7_C10_VGNfc` (×2) | VGN 前向锥 | **FAIL** | `21.2` | `65.6` | `34.78°` | `0.583` | `21.8` | `0.016` | `15.17` |
| `S8 / B1_C05–C08` (×5) | 离线杯沿探针 | **PASS** | `26.6–27.5` | `36.2–44.9` | `36.3–37.4°` | `0.756–0.900` | `28.9–29.1` | `0.057–0.069` | `0.00` |

### 2. 核心实证结论（为何暂不制定统一 15 mm 夹深硬阈值）

1. **直接证伪“统一 15 mm 有效夹深硬阈值”**：6 幕真实失败的 VGN 试次有效夹深全部在 **`21.2–33.1 mm`**（远高于 15 mm），且其中失败的 `S2`（`33.1 mm`）甚至深于 5 幕全部通关的马克杯杯沿探针（`26.6–27.5 mm`）。
2. **真正区分真实 PhysX 成败的多维物理机理**（在 9 幕在线试次上）：
   - **水平质心偏心 `ecc_xy`**（在线/离线 AUC `1.000`，全 14 幕含杯沿探针 AUC **`0.958`**）：解析正例仅 `12.1–17.4 mm`，轻质马克杯 `118 g` 杯沿抓为 `36.2–44.9 mm`，而 VGN 失败例高达 **`42.8–65.6 mm`**（中位 `56.4 mm`），在 3 N 夹力下引发显著倾覆力矩导致前倾/滑脱；
   - **接触法向对置误差 `mean_antipodal_angle_err_deg`**：盒体解析正例 **`0.00°–4.43°`**，而 6 幕 VGN 失败例全部 **`34.8°–38.2°`**（斜咬盒体顶棱/角点）；
   - **双侧接触支撑平衡度 `bilateral_support_balance`**（全 14 幕 AUC `0.875`）：正例 **`0.756–1.000`**，VGN 失败例中位仅 **`0.53`**（`T1/T2` 低至 `0.211` 呈单侧推击）。
3. **关键在线部分视角陷阱实证**：在仅靠在线观测点云时，`bilateral_z_overlap_mm` 出现**完全反向信号**（解析正例中位 `0.34 mm` vs VGN 失败例 `15.25 mm`），因为低平视角下水平包夹盒体的后指必然落在未观测背面（`cavity_unknown_ratio = 0.355–0.367`），在线点云仅见前侧单面！这从实测层面严格证明：**绝对不能将在线未观测表面直接视为“无支撑/不存在”来制定简单双侧点云硬阈值**。

---

## 三、3D.3 零 Isaac Sim 依赖三维交互可视化工具

[grasp_scene_viewer_html.py](../../../../mobile_manipulator/viz/grasp_scene_viewer_html.py) 已实现纯 WebGL 独立交互 HTML 生成器，并自动将 `plotly.min.js`（`4.6 MB`）打包至同目录，**100% 离线浏览器秒开、零 Isaac Sim / 零后端服务依赖**。

### 1. 已完整支持的图层与交互控件

- **12 类独立可开关 3D 图层**：高分辨率目标点云、非目标动态障碍点云、融合背景点云、桌面/货架已知静态固定结构（半透明 3D 盒）、腕部相机位置与真实内参视锥、机器人底盘外包框与机械臂基座位置、局部 3D 占据栅格（未知 / 自由 / 目标与障碍与静态占用分色开关）、多抓取候选总览（按状态着色 + 接近向量）、单个选中抓姿的**真实冻结尺寸平行夹爪**（`32.0 × 31.93 × 66.93 mm` 双指 + `xarm_link6` 与 D435 掌部盒 + 局部 X/Y/Z 坐标轴 + 夹持内腔盒 + 左右接触点与红色法向量箭头 + 预抓取回退线框）。
- **实时筛选与诊断检视面板**：按抓取方法、评估/失败阶段、接近方向（顶抓 / 斜抓 / 水平侧抓）、最小原始分滑块、离线探针显示开关以及候选下拉框 / 上一个 / 下一个按钮切换，右侧同步显示该候选全部在线与离线诊断指标、不同底盘站位评估明细与碰撞拒绝原因。

### 2. 本轮已导出的 5 份代表性 2v 场景交互可视化文件

- 总导航索引：[index.html](../../../../generated/experiments/exp06_batch3/visualizations/index.html)
- 普通盒空货架：[C02_shelf_simple_box_2v_viewer.html](../../../../generated/experiments/exp06_batch3/visualizations/C02_shelf_simple_box_2v_viewer.html)（`170 / 612` 候选，`1.3 MB`）
- 长盒沿接近方向：[C04_shelf_pudding_long_x_2v_viewer.html](../../../../generated/experiments/exp06_batch3/visualizations/C04_shelf_pudding_long_x_2v_viewer.html)（`131 / 573` 候选，`1.1 MB`）
- 异形马克杯（把手朝侧，含在线 EdgeGraspNet/GraspGen-X 与离线探针同框）：[C06_shelf_mug_handle_side_2v_viewer.html](../../../../generated/experiments/exp06_batch3/visualizations/C06_shelf_mug_handle_side_2v_viewer.html)（`123 / 565` 候选，`1.1 MB`）
- 异形马克杯（把手朝背遮挡）：[C08_shelf_mug_handle_back_2v_viewer.html](../../../../generated/experiments/exp06_batch3/visualizations/C08_shelf_mug_handle_back_2v_viewer.html)（`124 / 566` 候选，`1.1 MB`）
- 窄通道邻物阻挡（含碰撞拒绝与 `base_ik_unreachable` 分布）：[C10_shelf_pudding_corridor_neighbor_2v_viewer.html](../../../../generated/experiments/exp06_batch3/visualizations/C10_shelf_pudding_corridor_neighbor_2v_viewer.html)（`134 / 576` 候选，`1.2 MB`）

---

## 四、复现命令

```bash
# 1. 第二批 14 幕 PhysX 试次九类诊断解释力分析（~10 s，纯 CPU）
python3 launch/experiments/exp06_batch3/analyze_task3d2_batch2_physx_diagnostics.py

# 2. 统一候选库全量构建 + 5 份离线 3D 交互 HTML 导出
"$HOME/miniconda3/envs/env_graspgenx/bin/python" launch/experiments/exp06_batch3/build_task3d_store_and_viz.py
```
