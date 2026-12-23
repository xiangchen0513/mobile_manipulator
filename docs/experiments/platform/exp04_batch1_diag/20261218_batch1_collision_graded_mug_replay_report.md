# 第一批诊断报告：夹爪碰撞审计、分级场景对照、025_mug 存在性验证与离线观测回放

- **日期**：2026-12-18
- **分支 / 基线**：`research/active-view-ppo`（基线 `3bc54a2`，本地待评审改动未提交/未推送）
- **运行硬件与仿真口径**：笔记本主机（Intel i7-10750H, 15.8 GiB RAM, RTX 2060 6 GB），严格单 Isaac Sim 实例运行（`--headless --enable_cameras --device cpu --render-gpu 0 --rendering_mode performance`）；默认接触速度锁定 **`0.35 rad/s`**；纯 CPU 离线回放与单测零 Isaac Sim 依赖。
- **保留与隔离声明**：`H1–H4`、`Exp04 v0.1` 旧场景、正式 `B5`、冻结夹爪、`CarNav` 与未提交交接文档均保持原样；在线流程零三维真值、零资产 ID、零真值包围盒；不涉及训练、推挤重排或感知网络改动。

## 本批回答的核心研究问题

1. **Q5（碰撞验证链与真实物理接触）**：现有解析与外部点云候选的碰撞检查是否存在盲区（掌部、手指提前触目标、闭合扫掠夹邻物、`held_spec` 缺失静默放行、运行时预期夹持与非预期碰撞混淆）？补齐后能否用最小反例在纯 CPU 与真实 PhysX 中准确拦截与归因？
2. **Q4（异形物品局部抓法存在性与候选生成边界）**：YCB `025_mug` 在 PhysX `convexDecomposition` 下的实际碰撞体是否封死了把手孔或中空杯腔？在**不改动冻结夹爪、不放宽 80 mm 夹持阈值**的前提下，是否存在完整物理可行的局部抓法，从而区分“硬件不可行”与“候选生成器表达受限”？
3. **Q1 / Q4（分级场景对照与邻物干预解耦）**：在完全对齐的相对底盘位姿 `(0.28, 0.00, 0.0)`、支撑面高度 `0.50 m`、目标距离 `x = 1.05 m`、首帧/补观视角（`SV_front_mid` / `SV_left_oblique`）、虚拟出架线 `x = 0.90 m` 与抓后 `shelf_extract` 轨迹下，开放桌面 vs 空货架、以及纯视线遮挡 vs 纯通道阻挡邻物，分别对居中基线 **A** (`centered_analytical`) 与非居中基线 **C** (`offcenter_analytical`) 造成什么可复现差异？

---

## 一、夹爪碰撞链审计、代码补全与最小反例验证

### 1.1 代码级逐项核查与补齐

对 [grasp_interface.py](../../../../mobile_manipulator/perception/grasp_interface.py) 与 [grasp_executor_6dof.py](../../../../mobile_manipulator/tasks/grasp_executor_6dof.py) 的逐项审计发现了 **4 处实际盲区**，已全部补齐并通过 22/22 项纯 CPU 单元测试（含新增专项测试 [test_collision_audit_and_replay.py](../../../../tests/grasping/test_collision_audit_and_replay.py)）：

| 检查环节 | 审计前状态（解析候选 A/C vs 外部纯点云候选） | 发现的盲区 | 本批补齐方案与在线隔离 |
| :--- | :--- | :--- | :--- |
| **掌部检查（Palm vs Target）** | 解析生成器内部对拟合 OBB 有近似检查；外部候选（如后续 VGN）在 `grasp_interface.py` 中无掌部碰目标检查 | 外部候选仅经静态+障碍 `UsdCollisionValidator`，未排除目标点云被掌部（`z_tool < 107.6 mm`）撞击 | 新增 `check_adapted_grasp_online_collisions()`：基于在线观测 `target_points_w`，以冻结夹爪真实尺寸检查掌部区是否有目标点侵入（`col:palm_hits_target`） |
| **手指提前碰目标（Open Finger vs Target）** | 解析生成器仅依赖拟合宽度；外部点云路径无预开口手指体素检查 | 预开口偏小或姿态偏斜时，张开手指在接近阶段直接撞击/推飞目标 | 在 `check_adapted_grasp_online_collisions()` 中按冻结手指实体包络检查预开口左右指区域是否有目标点侵入（`col:finger_early_hit_target`），同时统计指间预期夹持点数 |
| **闭合扫掠夹邻物（Closing Sweep vs Neighbor）** | `v_app` 仅查预开口位姿，`ext_val` 仅查闭合后持物位姿 | 两指从 `pre_open` 收拢至 `target_width` 时，**指间空腔内的邻物**可能被夹住却同时漏过开/闭两态检查 | 双层补全：① Stage 2 点云层检查闭合扫掠腔内是否含 `obstacle_points_w`（`col:closing_hits_obstacle`）；② Stage 3 规划器新增 `UsdCollisionValidator.check_gripper_closing_sweep()`，对所有障碍/固定结构做完整闭合扫掠 OBB 检查（`L3_closing_sweep_collision`） |
| **持物出架刮蹭与 `held_spec` 缺失审计** | `grasp_interface.py` 注释写有“点云 AABB 回退”，但代码仅读取 `obs.est_geometry.valid` | **关键缺陷**：外部纯点云路径（`est_geometry=None`）下 `held_spec=None`，`GraspPlanner6D.plan()` 静默跳过持物碰撞检查却返回 `valid=True` | 新增 `build_online_held_proxy_from_points()`：无有效拟合时仅用在线 `target_points_w` 构造保守 AABB 持物代理并显式标注 `observed_points_aabb_back_unknown`（严禁真值补齐）；规划结果新增 `held_object_checked` 与 `held_object_proxy_source`，并默认开启 `require_held_object_check=True`，若 `held_spec` 仍缺失则明确记录 `none_unchecked` 并拒绝（`L4_held_object_unchecked`），绝不计为安全通过 |
| **运行时预期接触 vs 非预期碰撞分离** | `ContactPolicy` 对全部 `Robot <-> Object` 设 `shared_stop=False`，`execute_grasp_6dof` 仅以 `obstacle_max_drift_m > 30 mm` 判撞邻物 | 掌部顶撞目标、接近阶段指尖擦撞目标、或仅造成 1–2 mm 邻物漂移的真实碰撞会被旧统计吞掉 | 在 [capture_and_verify_batch1_isaac.py](../../../../launch/experiments/exp04_batch1_diag/capture_and_verify_batch1_isaac.py) 新增 120 Hz 分阶段接触审计器 `PhaseContactAuditor`，逐物理步区分 `expected_finger_target_clamp` 与 6 类非预期接触（`finger_target_during_approach`、`unexpected_palm_or_arm_target`、`unexpected_robot_neighbor`、`unexpected_robot_fixture`、`unexpected_held_target_neighbor`、`unexpected_held_target_floor_drag`） |

### 1.2 最小反例验证（纯 CPU 点云路径 + 真实 PhysX 接触实测）

1. **纯 CPU 纯点云路径单测（`est_geometry=None`，[test_collision_audit_and_replay.py](../../../../tests/grasping/test_collision_audit_and_replay.py)）**：
   - 合法纯点云抓姿：自动构建 `held_object_proxy_source = "observed_points_aabb"`，`held_object_checked = True`，通过全部检查并成功规划；
   - 4 个故意违规抓姿全部按预期精准拦截：掌撞目标（`col:palm_hits_target`）、预开口偏小提前碰目标（`col:finger_early_hit_target`）、闭合扫掠夹邻物（Stage 2 `col:closing_hits_obstacle` 与 Stage 3 `L3_closing_sweep_collision` 双重验证）、持物代理出架刮蹭货架顶板（`L4_extract` 拦截）；
   - 显式传入缺失 `held_spec` 且无点云时：正确标记 `held_object_checked=False, held_object_proxy_source="none_unchecked"` 并以 `L4_held_object_unchecked` 拒绝；
   - 同时验证 `save_observation_case` 的在线文件目录不含任何 `gt_*` 或 `offline_gt` 泄漏字段。

2. **真实 PhysX 最小反例实测（`0.35 rad/s` 默认接触速度，CPU PhysX）**：

| 试验用例 | 构造意图 | 任务结局 | 抬升 / 出界净空 / 滑移 | 目标位移 (接近 / 闭合) | 邻物漂移 | 120 Hz 分阶段接触审计（预期夹持 vs 非预期接触） | 结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `C01:A_1v` / `C_1v` / `C_1v_repeat` | 合法抓姿正对照及重复性复验 | **PASS** (3/3) | `12.40–12.42 cm` / `+17.66..+17.73 mm` / `0.01 mm` | `0.00 / 2.82–2.97 mm` | `0.00 mm` | `exp=4,878` 步；**`0` 非预期接触** | 可重复、干净无意外接触 |
| `C01:counterexample_palm_hit_target` | 故意缩短 `tcp_z` 至 `0.115 m` 令掌部压向目标 | `PASS`（仅靠旧指标易漏报） | `12.32 cm` / `+4.30 mm` / `0.01 mm` | **`13.22` / `13.54 mm`** | `0.00 mm` | `exp=4,914` 步；**`unexpected_palm_or_arm_target = 2,698` 步**（从 `approach` 起即顶推目标） | 仅靠旧抬升判据会误放行；新审计准确捕获掌部撞目标 |
| `C01:counterexample_finger_early_hit_target` | 故意将 `56 mm` 盒的 `pre_open` 压窄至 `44 mm` | **FAIL (`L6_lift`)** | `0.00 cm` / `-234.47 mm` / `241.24 mm` | **`45.42` / `45.89 mm`** | `0.00 mm` | **`finger_target_during_approach = 544` 步**，夹空（`gap=2.22 mm`），`floor_drag=1,056` | 证实接近阶段提前碰目标将把轻盒推飞致夹空 |
| `C10:C04_orig_traj_counterexample` | 在通道阻挡邻物场景强行回放原空架 `C04` 成功轨迹 | `PASS`（旧漂移阈值漏检！） | `12.42 cm` / `+31.25 mm` / `0.26 mm` | `0.00 / 6.76 mm` | **`1.23 mm`**（`< 30 mm`！） | **`unexpected_robot_neighbor = 222` 步**（`xarm_left_finger <-> Obj_can` 于 `approach/close`），另 `palm_target=3,144` | **关键证据**：邻物仅微移 `1.23 mm` 低于旧 `30 mm` 漂移门槛，但实为真实夹指撞击邻物，证明必须结合逐接触对审计 |

---

## 二、`025_mug` 实际 PhysX 碰撞体审计与局部抓法存在性验证

### 2.1 真实烘焙 PhysX `convexDecomposition` 碰撞体剖面核查

独立运行 [inspect_mug_physx_collider.py](../../../../launch/experiments/exp04_batch1_diag/inspect_mug_physx_collider.py)（加载与正式仿真完全一致的 `assets/ycb/processed/025_mug/025_mug.usda`，开启 `enable_scene_query_support=True`，实测结果落盘 [mug_physx_collider_audit.json](../../../../generated/experiments/exp04_batch1_diag/mug_physx_collider_audit.json)），并与真实扫描网格 `025_mug_geom.npz` 叠图（见 [fig1_mug_collider_and_finger_overlay.png](../../../../generated/experiments/exp04_batch1_diag/figures/fig1_mug_collider_and_finger_overlay.png)）：

![YCB 025_mug 真实扫描网格 vs PhysX convexDecomposition 碰撞体 vs 冻结平行手指叠图](../../../../generated/experiments/exp04_batch1_diag/figures/fig1_mug_collider_and_finger_overlay.png)

核心量化结论（自检 `api_self_check_ok = True`：`wall_hit=True, air_hit=False`，三剖面命中单元 `880 / 569 / 388`）：

1. **杯身外径与把手孔净空**：
   - 真实扫描网格杯身外径 **`81.61 mm`**（超出冻结 `80 mm` 硬阈值 `1.61 mm`），把手在 canonical 系下指向 `-35.34°`，向外伸出 `29.9 mm`，把手杆截面厚 `14.2 mm`；原始网格把手孔净空为 **`21.3 mm`（径向）× `42.0 mm`（垂向）**。
   - 真实烘焙的 PhysX `convexDecomposition` **未封死把手孔**（核心区域自由率 `83.92%`），但凸分解壳体将实际可通行窗口收窄至 **`17.0 mm`（径向）× `36.0 mm`（垂向）**。
   - 冻结平行手指实体截面为 **`32.00 mm × 31.93 mm`**（长度 `66.93 mm`），PhysX 实测 `overlap_box` 校验确认 **`finger_through_handle_hole_collides = True`**。因此，**手指穿入把手孔在原始几何与 PhysX 凸分解下均存在 `> 10 mm` 实体干涉，属于硬物理不可行（而非凸分解封孔误杀）**。
2. **中空杯腔与外捏把手净空**：
   - 真实 PhysX `convexDecomposition` **完整保留了上半中空杯腔**（`z ∈ [0, +35] mm` 自由率 **`100.0%`**，`z = +15 mm` 处开放内径 **`72.0 mm`**；扫描网格本身在下半腔 `z < 0` 存在向内收窄的内壁凸起，图 1B 清晰可见 PhysX 忠实包覆了该形貌，故探针若下探至 `z = -1.5 mm` 会触及下壁凸起，而在上半腔 `z ≥ +5 mm` 伸入单指 `31.93 mm` 拥有充裕余量）。
   - 外捏把手（双指不穿孔、沿把手切向夹持 `14.2 mm` 把手杆）：PhysX `overlap_box` 实测双指预开口均无碰撞（`ext_handle_preopen_pos/neg_finger_collides = False / False`，图 1C）。

### 2.2 离线手选局部抓法存在性验证（严格与在线算法分栏，冻结夹爪与 80 mm 阈值不变）

> **口径隔离声明**：下表上半部分为**离线手选存在性探针**（仅用于在冻结硬件下验证物理上是否存在可行局部解，不计入任何在线算法指标）；下半部分为在线算法 **A / C** 在相同场景的真实结果。

| 抓法来源 / 类别 | 测试条件 | 规划 / 离线 `v2` 状态 | PhysX 结局 (`0.35 rad/s`) | 抬升 / 出界净空 / 开口 | 滑移 / 倾角 | 非预期接触 | 归因说明 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **离线反例**：穿把手孔 `mug_handle_hole_entry_counterexample` | `C05`（桌面，把手朝侧） | `plan=False (ik_no_comfort_solution)`，`v2=False (fT=-15.6mm, pT=-4.3mm)` | 未执行（规划与几何双拒） | — | — | — | 保留硬失败证据：31.93 mm 冻结手指无法穿入 17–21 mm 把手孔 |
| **离线探针**：外捏把手 `mug_handle_ext_pinch`（不穿孔，夹 14.2 mm 把手杆，`pitch=40°, az=-20°`） | `C05` 桌面 / `C06` 空架（把手朝侧） | `plan=True`, `v2=True` | **FAIL (`L6_lift`)** (0/2) | `8.34 / 8.23 cm` (`<10cm`)；出界 `+45.65 / +46.33 mm`；`gap=27.83 mm` | **`62.08 / 63.57 mm`**；**倾角 `52.1° / 53.6°`** | **`floor_drag = 1,406 / 1,410`** | 虽成功抓拉出架，但侧悬把手力矩致杯体严重下垂倾斜、杯底拖地，未能达到 `≥10 cm` 抬升；且把手朝背（`C07/C08`）完全无入口 |
| **离线探针**：斜向杯沿夹持 `mug_front_rim_pinch`（单指入上半腔 + 外指夹前壁，`pitch=40°, az=-20°`） | `C05` 桌面（朝侧）<br>`C06` 空架（朝侧）<br>`C07` 桌面（朝背）<br>`C08` 空架（朝背） | `plan=True`, `v2=True` (4/4) | **PASS (4/4 完整物理解)** | `13.85 cm / +13.55 mm / 11.13 mm`<br>`13.89 cm / +13.82 mm / 11.18 mm`<br>`14.06 cm / +3.12 mm / 18.96 mm`<br>`14.05 cm / +3.03 mm / 18.96 mm` | `0.00 mm / 26.8°`<br>`0.00 mm / 26.8°`<br>`0.03 mm / 25.2°`<br>`0.01 mm / 25.4°` | **`0` 非预期接触（4/4 全部 `False`）** | **核心发现**：冻结夹爪与 80 mm 阈值下，斜向杯沿薄壁局部夹持在桌面/货架 × 把手朝侧/朝背 **4/4 稳定通过全物理出架与 2 s 悬停**（倾斜 ~26° 为杯沿自重自然下垂，零滑移、零拖地、零碰架） |
| **在线算法 A & C**（`1v` 与 `2v`） | `C05 / C06 / C07 / C08` | `raw=2–3 -> L1=0`（全部因 `width=80.8 mm > 80 mm` 被拒） | 未执行（`no_feasible_plan`） | — | — | — | **瓶颈定性**：`025_mug` 零解不是夹爪硬件做不到，而是当前圆柱图元拟合+整物居中采样无法表达杯沿/局部结构，这正是第二批引入点云/TSDF 局部抓取生成器（VGN）的直接检验场景 |

---

## 三、10 组分级条件（8 基础 + 2 邻物干预）离线回放与物理验证总览

### 3.1 实验控制与视觉总览

全部 10 组条件共享严格一致的控制变量：相对底盘位姿 `(0.28, 0.00, 0.0)`、支撑面高度 `0.50 m`、目标中心 `(1.05, 0.00)`、首视点 `SV_front_mid` + 固定补观 `SV_left_oblique`（`640×480`, `depth_unit="m"`, `ROS optical` 相机系）、统一虚拟出架线 `x = 0.90 m`、统一抓后 `shelf_extract` 轨迹（开放桌面复用与 `exp04_rack35_mixed` 对偶的独立新场景 `exp04_table50_mixed`，无需改动任何抓后动作）、精规划上限 `K = 16`、默认接触速度 `0.35 rad/s`。10 组条件的保存观测帧与目标/障碍掩膜见 [fig2_graded_views_and_masks.png](../../../../generated/experiments/exp04_batch1_diag/figures/fig2_graded_views_and_masks.png)，A vs C 规划可行数与分项耗时见 [fig3_batch1_a_vs_c_summary.png](../../../../generated/experiments/exp04_batch1_diag/figures/fig3_batch1_a_vs_c_summary.png)。

![10 组分级条件保存的首帧与补观 RGB+掩膜叠图总览](../../../../generated/experiments/exp04_batch1_diag/figures/fig2_graded_views_and_masks.png)

![C01–C10 在线 A vs C 规划可行数、分项耗时与 PhysX 结果汇总](../../../../generated/experiments/exp04_batch1_diag/figures/fig3_batch1_a_vs_c_summary.png)

### 3.2 逐例总表（纯 CPU 离线回放 `K=16` + 真实 PhysX `0.35 rad/s`）

> 表中候选漏斗列为 `原始 / 适配 / L1 / 预筛 / 进入规划 / 规划可行`，耗时列严格拆分为 `gen / adapt / plan / total (ms)`（纯 CPU 零 Isaac 实测）；`在线解层级` 仅统计在线算法 A/C，离线存在性探针单列于末列。

| 条件 ID（场景 × 物体） | 视角 | 融合误差 `cE` / 拟合尺寸 (mm) | 方法 | 候选漏斗 (`raw/adp/L1/pre/ent/feas`) | 纯 CPU 分项耗时 `gen / adp / plan / tot (ms)` | PhysX 验证结局 (`0.35 rad/s`, 出界 / 抬升 / 非预期接触) | 解的归类（在线 vs 离线存在性） |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **C01** 开放桌面 · `simple_box` | 1v | `12.11 mm`<br>`51.8×54.2×95.3` | A<br>C | `34/34/34/30/16/11`<br>`50/50/50/35/16/11` | `25.9 / 3.1 / 1202.8 / 1259.0`<br>`74.6 / 4.4 / 1171.4 / 1291.5` | A: **PASS** (`+17.66 mm, 12.42 cm, 0 unexp`)<br>C: **PASS** (`+17.73 mm, 12.40 cm, 0 unexp`)；**复验 PASS** (`+17.66 mm`) | **完整物理解**（A/C 均干净通关，100% 可重复） |
| **C01** 开放桌面 · `simple_box` | 2v | `1.80 mm`<br>`54.0×74.1×95.3` | A<br>C | `24/24/24/22/16/7`<br>`38/38/38/35/16/8` | `25.6 / 2.2 / 1160.9 / 1211.4`<br>`112.2 / 3.6 / 1144.0 / 1296.2` | 未重复执行（1v 已验证完整物理解；2v `v2=True, pT=4.95/4.66 mm`） | 同上（2v 规划解均 `v2=True`） |
| **C02** 空货架 · `simple_box` | 1v | `12.11 mm`<br>`51.8×54.2×95.3` | A<br>C | `34/34/34/30/16/11`<br>`50/50/50/35/16/11` | `24.9 / 3.0 / 2317.3 / 2371.7`<br>`75.4 / 4.4 / 2415.5 / 2538.1` | A: **PASS** (`+17.66 mm, 12.42 cm, 0 unexp`)<br>C: **PASS** (`+17.73 mm, 12.40 cm, 0 unexp`) | **完整物理解**（与桌面物理结果完全一致，仅货架壁板使 `plan_ms` 增约 `1.9–2.1×`） |
| **C02** 空货架 · `simple_box` | 2v | `1.80 mm`<br>`54.0×74.1×95.3` | A<br>C | `24/24/24/22/16/7`<br>`38/38/38/35/16/8` | `26.8 / 2.5 / 1896.0 / 1956.0`<br>`105.6 / 3.8 / 2075.6 / 2225.9` | 未重复执行（1v 已验证完整物理解；2v 规划与 C01 一致） | 同上 |
| **C03** 开放桌面 · `008_pudding_box` 长 X | 1v | `26.34 mm`<br>`32.7×59.7×89.9` | A<br>C | `18/18/18/15/15/9`<br>`29/29/29/19/16/8` | `12.8 / 1.6 / 1098.8 / 1127.3`<br>`45.6 / 2.7 / 1163.4 / 1236.4` | A: **FAIL (`L6_extract`)** (`-8.87 mm, 12.15 cm, 0 unexp`)<br>C: **FAIL (`L6_extract`)** (`-8.67 mm, 12.15 cm, 0 unexp`) | **仅规划解**（单视低估后界致虚拟出架线未完全离唇） |
| **C03** 开放桌面 · `008_pudding_box` 长 X | 2v | `5.96 mm`<br>`31.8×101.2×89.8` | A<br>C | `1/1/1/1/1/1`<br>`19/19/19/18/16/9` | `14.9 / 0.1 / 74.2 / 90.0`<br>`55.4 / 2.1 / 1344.9 / 1424.2` | A: **PASS** (`+30.58 mm, 12.45 cm`, **掌轻触 `3,056` 步**)<br>C: **PASS** (`+30.56 mm, 12.44 cm`, **掌轻触 `3,050` 步**) | **完整物理解（带次毫米掌隙待修项，见 §3.3）** |
| **C04** 空货架 · `008_pudding_box` 长 X | 1v | `26.41 mm`<br>`32.7×59.5×89.9` | A<br>C | `18/18/18/15/15/9`<br>`29/29/29/19/16/8` | `13.0 / 1.6 / 1980.0 / 2008.7`<br>`44.8 / 2.7 / 1969.5 / 2039.3` | A: **FAIL (`L6_extract`)** (`-9.62 mm, 12.14 cm, 0 unexp`)<br>C: **FAIL (`L6_extract`)** (`-9.47 mm, 12.15 cm, 0 unexp`) | **仅规划解**（与桌面 1v 完全对称失败） |
| **C04** 空货架 · `008_pudding_box` 长 X | 2v | `5.91 mm`<br>`31.8×101.4×89.8` | A<br>C | `1/1/1/1/1/1`<br>`19/19/19/18/16/9` | `16.1 / 0.1 / 267.5 / 284.6`<br>`92.2 / 3.8 / 3195.3 / 3326.9` | A: **PASS** (`+30.68 mm, 12.40 cm`, 掌轻触 `3,144`)<br>C: **PASS** (`+30.68 mm, 12.40 cm`, 掌轻触 `3,144`)；**复验逐位一致** | **完整物理解（带次毫米掌隙待修项，100% 可重复）** |
| **C05** 开放桌面 · `025_mug` 把手朝侧 | 1v / 2v | `5.68 / 5.73 mm`<br>`Ø80.8×80.9` | A<br>C | `3→2 / 3→2 / 0 / 0 / 0 / 0`<br>`3→2 / 3→2 / 0 / 0 / 0 / 0` | 2v: `31.9 / 0.2 / 0.0 / 32.1`<br>2v: `31.2 / 0.2 / 0.0 / 31.5` | A/C 未执行（`no_feasible_plan`, L1 `80.8>80mm`）；离线杯沿 **PASS** (`+13.55 mm, 0 unexp`)，外捏把手 **FAIL** (`dz=8.34cm`) | **在线尚未找到解**（离线已证存在无碰完整物理解） |
| **C06** 空货架 · `025_mug` 把手朝侧 | 1v / 2v | `5.65 / 5.72 mm`<br>`Ø80.8×80.9` | A<br>C | `2/2/0/0/0/0`<br>`2/2/0/0/0/0` | 2v: `30.3 / 0.2 / 0.0 / 30.5`<br>2v: `30.0 / 0.2 / 0.0 / 30.2` | A/C 未执行（`no_feasible_plan`, L1 `80.8>80mm`）；离线杯沿 **PASS** (`+13.82 mm, 0 unexp`)，外捏把手 **FAIL** (`dz=8.23cm`) | **在线尚未找到解**（离线已证存在无碰完整物理解） |
| **C07** 开放桌面 · `025_mug` 把手朝背 | 1v / 2v | `6.57 / 6.21 mm`<br>`Ø80.8×80.9` | A<br>C | `2/2/0/0/0/0`<br>`2/2/0/0/0/0` | 2v: `30.1 / 0.2 / 0.0 / 30.3`<br>2v: `30.4 / 0.2 / 0.0 / 30.6` | A/C 未执行（`no_feasible_plan`, L1 `80.8>80mm`）；离线杯沿 **PASS** (`+3.12 mm, 0 unexp`) | **在线尚未找到解**（离线已证存在无碰完整物理解） |
| **C08** 空货架 · `025_mug` 把手朝背 | 1v / 2v | `6.55 / 6.21 mm`<br>`Ø80.8×80.9` | A<br>C | `2/2/0/0/0/0`<br>`2/2/0/0/0/0` | 2v: `28.0 / 0.2 / 0.0 / 28.2`<br>2v: `28.2 / 0.2 / 0.0 / 28.4` | A/C 未执行（`no_feasible_plan`, L1 `80.8>80mm`）；离线杯沿 **PASS** (`+3.03 mm, 0 unexp`) | **在线尚未找到解**（离线已证存在无碰完整物理解） |
| **C09** 货架干预 · 仅挡视线（基于 `C04`） | 1v<br>2v | 1v `26.16 mm`<br>2v **`26.45 mm`** | A<br>C | 2v `18/18/18/17/16/7`<br>2v `30/30/30/21/16/7` | 2v: `17.9 / 2.3 / 3335.8 / 3377.5`<br>2v: `69.3 / 4.4 / 3341.1 / 3455.1` | 2v A/C 均 **FAIL (`L6_extract`)** (`-11.01 / -11.15 mm, 0 unexp`)；**原 C04 轨迹复核 PASS** (`+30.76 mm, 0 邻物接触, 0.00 mm 漂移`) | **仅规划解**（纯视线遮挡隔离成立；物理可行轨迹仍存在） |
| **C10** 货架干预 · 通道阻挡（基于 `C04`） | 1v<br>2v | 1v `26.23 mm`<br>2v **`5.59 mm`** | A<br>C | 2v `0/0/0/0/0/0`<br>2v `18/18/18/0/0/0` (`18` 例 `closing_hits_obstacle`) | 2v: `19.9 / 0.0 / 0.0 / 20.0`<br>2v: `75.4 / 2.7 / 0.0 / 104.1` | 2v A/C 均安全拒止（`no_feasible_plan`）；强行回放原 C04 轨迹 **实测撞邻物 `222` 步**（`obsDrift=1.23 mm`） | **在线安全拒止（固定底盘+现候选无解）**；纯通道阻挡隔离成立 |

**物理复验覆盖范围统计**：本批在 RTX 2060 笔记本单实例 CPU PhysX（`0.35 rad/s`）下累计完成 **29 次真实物理试验**，覆盖全部 10 组条件——包含：`C01`/`C02` 正对照及 `C01` 重复性复验（5 次）、`C01` 两个最小碰撞反例（2 次）、`C03`/`C04` 1v vs 2v 全部 A/C 对照及 `C04` 重复性复验（9 次）、`C05–C08` 离线杯沿 4/4 与外捏把手 2/2 存在性探针（6 次）、`C09`/`C10` 在线 A/C 与原轨迹干预复查（4 次）以及未执行安全拒止归因核对（`C05–C08` 与 `C10` 规划零解均按规则跳过动臂）。

### 3.3 四项关键实验结论

1. **桌面 vs 空货架（C01–C08 对偶比较）**：在严格对齐相对位姿、支撑面、视角与虚拟出架线后，**空货架本身未改变 4 组目标姿态的物理可行性定性结论**——`simple_box`（1v 双双 PASS）、`008_pudding_box`（1v 双双因 `-8.7..-9.6 mm` 未出虚拟线失败、2v 双双翻转为 `+30.6..+30.7 mm` PASS）、`025_mug`（在线均 0 解，离线杯沿夹持 4/4 PASS）；空货架的直接代价体现在碰撞体增多导致规划耗时上升约 **`1.8–2.4×`**（如 `C01 -> C02` 1v `plan_ms`: `1.20 s -> 2.32 s`）。
2. **`C09`（纯视线遮挡）与 `C10`（纯通道阻挡）双干预严格隔离成立**：
   - **`C09`**（`ycb_002_master_chef_can @ (0.945, +0.130)`）：首视点目标可见比例保持 **`99.93%`**，但补观 `SV_left_oblique` 目标可见面积骤降至空架的 **`18.74%`**（`13,780 -> 2,583 px`）；原空架 `C04` 成功轨迹在 `C09` 上规划复核 `valid=True`（`v2` 邻物净空 `fN=+20.93 mm, pN=+28.30 mm, extN=+64.63 mm`）且 PhysX 实测 **PASS**（`0.00 mm` 邻物漂移、`0` 邻物接触）。但因视线被挡，2v 融合无法看清后界（`cE=26.45 mm`），在线 A/C 双双退化为与 1v 相同的 `L6_extract` 失败（`-11.01 / -11.15 mm`）。
   - **`C10`**（`can @ (1.030, -0.072)`）：两视角目标可见面积 **`99.97% / 100.05%`**（零视觉遮挡，`cE=5.59 mm` 精度与空架一致），但原 `C04` 成功轨迹规划直接被 `approach_external_collision_risk (-17.9 mm, xarm_left_finger <-> Obj_can)` 拒绝（`v2 fN=-15.71 mm`），强行物理回放触发 **`222` 步真实夹指撞邻物**；而在线 **C** 在 Stage 2 通过新增的 `col:closing_hits_obstacle` **一次性拦截全部 18 个候选**（`plan_ms = 0.0 ms`），安全零动臂拒止。
3. **非居中基线 C 的候选覆盖优势 vs 新暴露的“次毫米掌隙排序缺陷”**：
   - 在 `C03`/`C04` 2v（长 X `101.4 mm` 布丁盒）上，居中基线 **A** 仅剩 **1** 个濒临失效的居中候选（`est_pg = 1.16 mm`，离线真值 `v2_pT = +0.64 mm`），而 **C** 实际产生了 **8–9** 个可行规划，其中 **7–8 个为真值掌隙 `+4.47..+9.53 mm` 的高质量 `front_offset` 解**（`shift = 16.7–22.4 mm`）。
   - **然而**，因为现行排序对 `centered`（偏心 `0 mm`）无惩罚、且 Stage 2 仅拦截 `< 0 mm` 的负掌隙，**C** 将 `est_pg = 1.16 mm`（真值 `0.64 mm`）的居中候选 `off_0043` 排在了第 1 位，导致 PhysX 中 `A_2v` 与 `C_2v` 执行了同一条次毫米掌隙轨迹，虽然顺利抽出（`+30.68 mm`），却被 `PhaseContactAuditor` 捕获到 **`3,050–3,144` 步 `xarm_link6 <-> Obj_ycb_008_pudding_box` 轻触意外接触**（闭合漂移 `6.82–6.94 mm`）。这一隐藏风险若无本批逐接触对审计极易被忽视。
4. **计时拆分规律**：无论 A 还是 C，**阶段三轨迹规划（`plan_ms`）占实际执行总耗时 `94%–98%`**，而候选生成（`gen_ms`）仅 `13–112 ms`、适配（`adapt_ms`）仅 `0.1–4.4 ms`。因此，**总耗时主要取决于实际进入规划的候选数（受 `K=16` 预算与前置过滤控制）**——当 A 因无候选而 `plan_ms = 0`（如 `C04 2v` A 仅 1 次规划 `267.5 ms` vs C 16 次规划 `3,195.3 ms`）时，C 的总耗时必然高于 A；当两者均打满 `K=16` 时（如 `C01/C02/C09`），两者总耗时基本持平（差距 `< 10%`）。

---

## 四、可复用观测数据、零 Isaac 离线回放与第二批（VGN）准备情况

### 4.1 保存格式与在线/离线物理隔离

10 组条件均已完整保存至 `generated/experiments/exp04_batch1_diag/obs_replay_v1/<case_id>/`（Git 忽略，本地持久化），读写模块见 [observation_replay.py](../../../../mobile_manipulator/perception/observation_replay.py)：

- **在线输入（仅允许在线算法读取）**：
  - `online_meta.json`：`schema_version="obs_replay_v1"`、`scene_name`、`scene_version`、`seed=20261218`、`target_class`、`floor_z_m=0.5`、`shelf_front_edge_x=0.9`、`retract_mode="shelf_extract"`、`base_pose_w`、`q_home`、`q_start_canon`、`depth_unit="m"`、`camera_frame_convention="ros_optical_x_right_y_down_z_forward"`、`mask_source="oracle_instance_seg_controlled"`、`static_fixture_shapes` 及各视角元数据；
  - `view_0_SV_front_mid.npz` / `view_1_SV_left_oblique.npz`：`rgb (480,640,3 uint8)`、`depth_m (480,640 float32)`、`valid_depth (bool)`、`K (3,3 float64)`、`T_world_optical (4,4 float64)`、`target_mask (bool)`、`obstacle_mask (bool)`、`q_view_actual (6,)`、`base_pose_w (3,)`。
- **离线验收真值（独立文件，在线流程严禁加载）**：
  - `offline_gt_meta.json`（含 `"warning": "OFFLINE_GT_ONLY_FORBIDDEN_IN_ONLINE_PIPELINE"`）+ `offline_gt.npz`（`gt_target_pos`、`gt_target_quat`、`gt_scene_body_names`、`gt_scene_body_poses`）。

### 4.2 零 Isaac Sim 纯 CPU 一键回放命令

无需启动 Isaac Sim，在仓库根目录直接运行（实测 10 场景 × `1v/2v` × A/C 全集 + `C09/C10` 干预复核共耗时 **`42.41 s`**）：

```bash
python3 launch/experiments/exp04_batch1_diag/replay_saved_observations.py \
    --dataset-dir generated/experiments/exp04_batch1_diag/obs_replay_v1 \
    --views 1 2 --k-budget 16 --eval-gt \
    --out-json generated/experiments/exp04_batch1_diag/replay_a_vs_c_summary.json
```

### 4.3 第二批（VGN 复现）接入准备情况

| 准备项 | 当前状态 | 说明 |
| :--- | :---: | :--- |
| 10 组标准离线 RGB-D 回放数据（米制深度 + `K` + `T_world_optical` + 目标/障碍掩膜 + 起始关节/底盘） | **已就绪 ✓** | 可直接构建 VGN 所需 TSDF 体积，覆盖简单正例（`C01/C02`）、长盒补观（`C03/C04`）、异形杯子双朝向（`C05–C08`）与视线/通道邻物对照（`C09/C10`） |
| 统一外部抓取接口 + 夹爪坐标系适配器（已含 `vgn_giga_panda` 约定与宽度/TCP 映射） | **已就绪 ✓** | [grasp_interface.py](../../../../mobile_manipulator/perception/grasp_interface.py) 支持外部候选跳过几何拟合直接进入 Stage 2/3/4 评估，并保留原排序 |
| 外部纯点云路径碰撞全链（掌部、提前碰目标、闭合扫掠邻物、点云 AABB `held_spec` 代理与未检拒止） | **已就绪 ✓** | 第二批接入 VGN 后可直接享受与 A/C 完全一致的四阶段安全校验与同预算 `K=16` 对比 |
| VGN 官方仓库源码、BSD-3-Clause/数据权重条款核实、隔离依赖与预训练权重获取 | **待第二批执行** | 严格按任务边界暂停，待本批评审通过后在第二批启动 |

---

## 五、上轮报告计时勘误与遗留问题

### 5.1 上轮报告计时表述勘误

已按要求核对 `generated/experiments/exp04_random_dev/v02_offcenter_abcd/zero_plan_and_offcenter_abcd.json` 原始分项计时，并在 [20261218_zero_plan_attribution_and_offcenter_abcd_report.md](../exp04_random_dev/20261218_zero_plan_attribution_and_offcenter_abcd_report.md)（原原始 JSON 保持原样未改）补充正式勘误说明：
- 原文将“单候选平均规划耗时”与“总耗时”混述为“耗时低于或持平 A”；
- 实际在 3 个新救回案例（`02_pudding_2v`、`03_v01_#12`、`04_v02_#11`）上，A 因 0 候选进入规划 `plan_ms = 0.0 ms`（`gen = 30.8–47.9 ms`），而 C 进入规划 `16 / 11 / 8` 次，`plan_ms = 3,045.6 / 2,477.7 / 2,465.9 ms`（`gen = 55.6–100.8 ms`）；在 `#28` 回退例上 A `2,706.4 ms`（10 次规划）vs C `5,983.7 ms`（15 次规划，`2.21×`）。准确表述应为：在相同规划预算下 `gen_ms` 增量仅几十毫秒，而实际总耗时随进入精规划的候选数线性增长。

### 5.2 遗留问题（提交共同评审，本批未擅自改参）

1. **`C03/C04` 2v 窄掌隙排序与最低掌隙阈值**：目前 Stage 2 掌部检查与排序仅拒绝 `< 0 mm` 负净空，导致 `C` 将真值掌隙仅 `0.64 mm` 的居中解排在 `+4.47..+9.53 mm` 的 `front_offset` 解之前，在 PhysX 中引发 `xarm_link6` 轻触目标。建议评审确认是否在下一阶段引入最小掌隙安全阈值（如 `3–4 mm`）或窄掌隙排序惩罚。
2. **离线 `025_mug` 杯沿夹持的 25°–27° 自然下垂与 `C07/C08` 把手朝背较窄出界余量（`+3.03 mm`）**：`mug_front_rim_pinch` 在单指入腔夹持单侧薄壁时，重力矩会令杯体稳定下垂约 `26°`（零滑移、零碰撞）；当把手朝背（`+X`）伸出时，后伸把手令抽出后界紧缩至 `+3.03..+3.12 mm`。后续 VGN 复现若产出杯沿抓姿，需重点验证其点云持物代理能否正确保守估计朝背把手的后撤距离。
3. **当前观测仍采用受控 `oracle_instance_seg_controlled` 掩膜**：本批为解耦几何、碰撞与生成器差异有意固定掩膜来源；后续第二批 VGN 若验证杯子/货架有效，需按需再叠真实分割模型对照。

---

## 附录：本批新增/修改关键代码与产物索引

- 核心代码更新：[scene_cfg.py](../../../../mobile_manipulator/scene/scene_cfg.py)（新增 `exp04_table50_mixed`）、[grasp_executor_6dof.py](../../../../mobile_manipulator/tasks/grasp_executor_6dof.py)（闭合扫掠检查与 `held_object_checked` 显式追踪）、[grasp_interface.py](../../../../mobile_manipulator/perception/grasp_interface.py)（纯在线点云 `held_spec` 代理与统一掌/指/闭合腔碰撞检查）、[observation_replay.py](../../../../mobile_manipulator/perception/observation_replay.py)（纯 CPU 观测保存与零 Isaac 回放模块）。
- 单元测试：[test_collision_audit_and_replay.py](../../../../tests/grasping/test_collision_audit_and_replay.py)（3/3，连同既有现代纯 CPU 单测共 22/22 PASS）。
- 实验脚本：[batch1_scenarios.py](../../../../launch/experiments/exp04_batch1_diag/batch1_scenarios.py)、[capture_and_verify_batch1_isaac.py](../../../../launch/experiments/exp04_batch1_diag/capture_and_verify_batch1_isaac.py)、[replay_saved_observations.py](../../../../launch/experiments/exp04_batch1_diag/replay_saved_observations.py)、[inspect_mug_physx_collider.py](../../../../launch/experiments/exp04_batch1_diag/inspect_mug_physx_collider.py)、[generate_batch1_figures.py](../../../../launch/experiments/exp04_batch1_diag/generate_batch1_figures.py)。
- 本地数据与图表（Git 忽略）：`generated/experiments/exp04_batch1_diag/obs_replay_v1/`、`replay_a_vs_c_summary.json`、`physx_batch1_table.json`、`physx_batch1_shelf.json`、`mug_physx_collider_audit.json`、`figures/fig1_mug_collider_and_finger_overlay.png`、`figures/fig2_graded_views_and_masks.png`、`figures/fig3_batch1_a_vs_c_summary.png`。
