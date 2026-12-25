# exp19 全机器人碰撞球几何精度与局部图外安全证据离线预检

2026-12-24 · platform · exp19_geometry_precheck · Q2 · Q12 · 待复核

## 结论与边界

本轮仅执行纯 CPU 离线预检，严格锁定只读冻结资产与 `exp17` 冻结主样本（`17b` B2 `C06 0038` 61 航点轨迹与配套 `C06_fresh_robot_filtered.npz`），未读取任何 `exp18` 数据或导入 `exp18` 脚本，未启动 Isaac Sim 或 GPU，未修改公共源码、配置、资产、历史实验或 `docs/experiments/platform/README.md`（索引留待 Codex 复核统一登记）。全程保持 `eligible_for_physical_submission = False`。本次审计不实施任何修复，仅保留可复现反例与原始证据：

1. **19A（碰撞球几何精度与漏碰风险）**：独立复算完全复现 Codex 先验探针（`0038` 首航点、开度 `57.45 mm`、默认 `2.0 mm` 配置、有效 `170` 球，排除 `27` 个禁用持物槽位）：左右夹指角点外露 **`5.8438 mm`**（Codex 探针 `5.84 mm`，差 `+0.0038 mm`），腕部 `xarm_link6` 角点外露 **`9.9099 mm`**（Codex 探针 `9.91 mm`，差 `-0.0001 mm`）。进一步确定性棱/面审计发现：**全表面最大正间隙并不止于 8 个角点**——因相邻球心步长大于 `2r`，左右夹指在 Z 向棱中点最大外露 **`6.1656 mm`**（1-Lipschitz 严格连续上界 **`6.1782 mm`**），腕部 `xarm_link6` 在 X-Y 面鞍点最大外露 **`13.8774 mm`**（严格上界 **`13.8965 mm`**），底盘原生 `Cube`（`mesh_0/box`，零盒保守性）角点外露 `17.51 mm` 而面鞍点达 **`53.41 mm`**（严格上界 `53.43 mm`），四轮在真实圆柱表面（`R=75.30 mm`）仍外露 **`53.15 mm`** 且球体在 45° 方向反超圆柱 `+25.01 mm`。三组可复现角点反例均证明参考 OBB 存在正体积交叠（`4.22 / 24.05 / 7137.09 mm³`）且 15 轴 SAT 为负（`-1.62 / -2.89 / -5.83 mm`），而全机器人 170 球仍有正净空（`+3.04 / +4.91 / +5.68 mm`），仅入 ESDF 时完整核验器放行 `LIMITED_OFFLINE_PASS`。
2. **19B（局部地图外安全证据与静态检查漏洞）**：在 `0038`（B2 图，152 个连续细分样本、`25,840` 次球检查）上，**图外越界共计 `13,859` 次（`53.63%`）**，严格互斥拆分为：球心在图外 `13,574` 次、球心在图内但原始球越界 `272` 次（`link4` 109 + `link5` 163）、仅扫掠膨胀越界 `13` 次（`link4` 6 + `link5` 7）；另有未合并的图内未知 `9,058` 次（其中 `710` 次与图外重叠）及地图不一致 `1,046` 次。**代码核查与最小解析对照暴露一处实质性覆盖漏洞**：`pregrasp_safety_verifier.py:906-908` 与 `usd_collision_validator.py:420,467-469` 的静态结构循环仅检查 `grp_a in ('arm', 'gripper')`，**完全跳过了 `group == 'base'` 的 `base_footprint` 全部 6 个子形状**。在清洁局部图解析对照中，放置于局部图外且深度穿透底盘车体（`-112.1 mm`）的**已知静态障碍**（已传入 `static_fixture_shapes`）获得 `static_fixture_violations = 0`，在 `static_fixture_only_declared` 下被完整核验器误放为 **`LIMITED_OFFLINE_PASS`**；同时图外未建模障碍（仅评估端可见）与远处安全对照的在线输入逐字节一致，证明腕部单目局部 ESDF 之外存在不可消除的动态传感盲区。

### 对三项核心问题的简答

1. **最值得优先修复的几何与覆盖缺口**：
   - **第一优先（规则性硬漏洞，零保守性争议）**：静态结构 OBB 循环跳过 `group == 'base'`（`base_footprint` 6 个子形状全部未检），导致 `static_fixture_only_declared` 声称“图外静态结构已覆核”却对已知静态障碍撞底盘完全失明；同时底盘原生 `Cube` (`mesh_0/box`) 与四轮 (`Cylinder`) 球覆盖面缺口高达 `53.4 mm / 53.1 mm`。
   - **第二优先（任务区球模型精度与缓冲不一致）**：纯 CPU 核验器对非手指加 `+2.0 mm` 缓冲而对平行双指采用 `0.0 mm` 缓冲（且与 `xarm6_model.py` cuRobo 全局 `2.0 mm` 缓冲配置口径不一致），加上 `link6`（`3×3×4`）和双指（`2×2×4`）在面鞍点/棱中点存在 `13.88 mm` 与 `6.17 mm` 球模型缺口，导致 ESDF 动态邻物/薄片可能漏检。
2. **现有检查真正覆盖的范围**：
   - `static_fixture_obb`（15 轴 OBB SAT）：**仅覆盖 `arm_links (link1..5)`、`wrist (link6)`、`fingers`；完全不覆盖 `base`（0/6 子形状）**。
   - `self_collision_obb`（15 轴 OBB SAT）：36 对无序连杆对中仅检 **15 对**（`{link6, 双指} × {base, link1..3}` 及 `{link3..5} × base`），忽略 21 对（含 `base × {link1,2}`、`link1/2 × link3..5`、`link4/5 × {link6, 双指}`、双指互碰）。
   - `predicted_target_proxy`：覆盖全部 170 球（圆柱代理按 `[2r, 2r, h]` 盒近似）。
   - `local_esdf_volume`：仅覆盖世界系 `0.80 × 0.80 × 0.60 m` 局部盒（`x∈[0.65,1.45], y∈[-0.40,0.40], z∈[0.42,1.02]`）内已观测且局部自洽体素——对 `0038` 而言，`base` 与 `link1..3` 100% 位于图外，`link4..5` 跨边界，`link6` 与双指 100% 在图内但受单视遮挡存在图内未知与不一致。
3. **仍需新增哪些证据**：
   - **静态/几何证据**：将 `base` 纳入静态结构 OBB 检查并区分底盘原生 `Cube` / 真实 `Cylinder`；核验真实 USD `convexHull` 网格（而非仅 AABB 缓存）以区分夹指/腕部角点的真实物理穿透与参考盒保守性；统一规划器与核验器对双指的半径缓冲契约。
   - **图外传感证据**：腕部近距局部 ESDF 天生无法覆盖底盘与后臂，若需在存在未建模障碍的环境下放行，必须新增底盘级全向传感（如车载 `mid360` LiDAR 占据/距离场或固定外部监测）覆盖 `x < 0.65 m` 及底盘周身，或在无全向传感时严格禁止以 `static_fixture_only_declared` 放行未建模图外区域。

## 问题、对照与判据

- **19A（碰撞球几何审计）**：核查默认核验器 170 有效球（排除 27 个持物槽位）相对冻结 USD 碰撞缓存 OBB 的确定性覆盖（8 角点、12 棱 `h≤1.0 mm`、6 面 `h≤2.0 mm` + 1-Lipschitz 分支定界严格连续上界 `tol=0.02 mm`），对比“仅同连杆/子形状球”与“全机器人 170 球”，检验 `0038` 首/中/末三航点（`0, 30, 60`）× 三合法开度（`57.45 / 2.00 / 88.00 mm`）的 FK 对齐与开度耦合，复现 Codex 先验探针并构造 3 组漏碰反例 + 明确相交对照 + 明确分离对照，严格区分**球模型误差、参考盒保守性、完整核验器最终裁决**。
- **19B（局部图外安全证据审计）**：固定同一 61 航点轨迹 `0038` 与冻结 B2 图，沿用默认连续细分与扫掠半径，逐连杆拆清互斥三类图外越界与非合并图内未知/不一致/重叠计数/独立球数/首现位置/最大越界距离；对照 `require_sensor_evidence` 与 `static_fixture_only_declared`；列出 5 类核验分支真实检查范围；在真实 B2 图与清洁合成局部图两套背景下做 5 组图外最小解析对照（C1 已知静态障穿透底盘、C2 穿透后臂、C3 远离对照、C4/C5 仅评估可见未建模障），严禁向在线分支泄漏评估真值。

## 配置、版本、数据划分与预算

- **Git 与代码基线**：分支 `research/active-view-ppo`，`HEAD = 6839a1d`（只读核验，零 Git 写操作）。
- **只读锁定输入（均通过 `exp17/manifest.sha256` 校验与同源哈希复核）**：
  - 冻结运动学与碰撞资产：`description/runtime/kinematics_v02.urdf`、`mobile_manipulator/assets/parallel_gripper_usd_colliders.json`
  - 主轨迹：`generated/experiments/exp17_fresh_replan/20261224_110500_exp17_fresh_replan/17b/trajectories/C06_fresh__edgegrasp_std__edgegrasp_std_0038__b2_nvblox_filtered.npz`（`61 × 6`，`pregrasp_opening_m = 0.05745 m`，`base_pose_w = [0.279804, -0.000043, -0.000858]`，`q_traj[0]` 与 `q_start_rad` 差 `5.96e-8 rad`）
  - 配套地图：`maps/b2_nvblox/C06_fresh_robot_filtered.npz`（`frame_id = world`，`units = m`，`80 × 80 × 60`，`voxel_size = 0.01 m`，中心 `[1.05, 0.0, 0.72]`，`map_version_hash = a080dd26ecc161ee`）
  - 同源输入：`inputs/C06_mug_1view_front_mid_fresh_pred_input.json`（37 个静态结构盒、`predicted_target_proxy_sha256 = c049825eddf2d2dca81cdddf2ca300bf93579595ce82d395111e57b621f368d6`、`bound_record`）
- **核验配置**：`PregraspSafetyVerifierConfig` 默认值（`limit_mode='comfort'`、`max_sphere_step_m=0.005`、`max_joint_step_rad=0.025`、`apply_swept_half_step_pad=True`、`static_clearance_m=0.002`、`self_clearance_m=0.003`、`collision_sphere_buffer_m=0.002`）。
- **算力与隔离预算**：纯 CPU 离线单次执行约 `35–42 s`，零 GPU，零 Isaac Sim，零 `exp18` 输入/导入。

## 样本、分母、结果与异常

### 表 1（19A）：全机器人 170 有效球确定性几何覆盖与最小反例汇总（0038 首航点, 开度 57.45 mm）

有效分母为 **`170` 球**（`base=34`、`arm_links=68`、`wrist=36`、`fingers=32`），`27` 个禁用 `attached_object` 槽位（`r=-100.0`）不计入分母。`RobotSphereKinematicsModel` 与 `UsdCollisionValidator._robot_body_poses` 在全部 3 航点（`0, 30, 60`）× 3 开度（`57.45 / 2.00 / 88.00 mm`）共 9 组构型下 FK 完全对齐（`link6` 位置差 `0.000000 mm`，旋转 Frobenius 差 `0.0`，双指中心均值差 `< 1e-4 mm`）。

| 机器人子形状（USD 类型 / 近似） | 球数 / 核验缓冲 | 仅本连杆/子形状最大正间隙 (离散 / 严格上界, mm) | 全 170 球角点最大间隙 (mm) | 全 170 球全表面最大间隙 (离散 / 严格上界, mm) | 全 170 球面未覆盖比 | 球相对 OBB 最大外溢 (mm) | 几何保守性与误差归因 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `base:collisions` (`Xform` / `convexHull` 合并 `mid360+link_base`) | 6 / +2.0 mm | 59.59 / 59.60 | 42.75 | 59.59 / 59.60 | 88.8% | 2.00 | 合并双零件为单盒，含强参考盒保守性 + 稀疏球隙 |
| `base:mesh_0/box` (`Cube` / 无近似) | 12 / +2.0 mm | 53.41 / 53.43 | 17.51 | 53.41 / 53.43 | 96.6% | 2.00 | **零参考盒保守性**，4×3×1 球面鞍点缺口纯属球模型误差 |
| `base:mesh_1..4/cylinder` ×4（缓存 OBB） | 各 4 / +2.0 mm | 57.11 / 57.12 | 13.37 | 51.86–53.49 / 53.50 | 93.9% | 2.00 | 缓存按外接 32 边形导出盒，XZ 盒角超真实圆柱 `31.71 mm` |
| `base:mesh_1..4/cylinder` ×4（**真实圆柱 `R=75.30 mm`**） | 各 4 / +2.0 mm | 57.11 / 58.51 | — | **53.15 / 54.55** | 91.9% | **25.01 (超圆柱)** | 球在 45° 溢真圆柱 `+25.0 mm`，0°/90° 轮缘仍欠覆盖 `53.1 mm` |
| `xarm_link1` (`Xform` / `convexHull`) | 12 / +2.0 mm | 29.50 / 29.52 | 15.73 | 29.50 / 29.52 | 69.6% | 2.00 | 臂身 `convexHull` OBB + 2×2×3 内接球隙 |
| `xarm_link2` (`Xform` / `convexHull`) | 20 / +2.0 mm | 40.37 / 40.39 | 24.20 | 40.37 / 40.39 | 86.3% | 2.00 | 臂身 `convexHull` OBB + 2×5×2 内接球隙 |
| `xarm_link3` (`Xform` / `convexHull`) | 12 / +2.0 mm | 32.69 / 32.71 | 23.80 | 32.69 / 32.71 | 78.9% | 2.00 | 臂身 `convexHull` OBB + 2×3×2 内接球隙 |
| `xarm_link4` (`Xform` / `convexHull`) | 12 / +2.0 mm | 40.72 / 40.74 | 13.53 | 40.72 / 40.74 | 80.1% | 2.00 | 臂身 `convexHull` OBB + 2×2×3 内接球隙 |
| `xarm_link5` (`Xform` / `convexHull`) | 12 / +2.0 mm | 19.79 / 19.81 | 15.47 | 19.79 / 19.81 | 85.8% | 2.00 | 臂身 `convexHull` OBB + 3×2×2 内接球隙 |
| `xarm_link6` (`Xform` / `convexHull` 含 D435 支架) | 36 / +2.0 mm | 13.88 / 13.90 | **9.91** (Codex: 9.91) | **13.88 / 13.90** | 81.2% | 2.00 | 3×3×4 球面鞍点较角点大 `3.97 mm`；含多网格合并盒保守性 |
| `xarm_left_finger` (`Mesh` / `convexHull`) | 16 / **0.0 mm** | 6.17 / 6.18 | **5.84** (Codex: 5.84) | **6.17 / 6.18** | 91.8% (本连杆 100%) | 0.00 | **0 mm 缓冲**；Z 向步长 `16.99 mm > 2r` 致棱中点大于角点；随开度 `2→57.45→88 mm` 未覆盖由 `88.8%→91.8%→97.6%` 升 |
| `xarm_right_finger` (`Mesh` / `convexHull`) | 16 / **0.0 mm** | 6.17 / 6.18 | **5.84** (Codex: 5.84) | **6.17 / 6.18** | 91.8% (本连杆 100%) | 0.00 | 与左指严格对称；`link6` 邻连杆球在缩窄开度时遮盖更多指根 |

**19A 最小可重放反例与对照（`0038` 首航点, 开度 `57.45 mm`, 精确 12 半空间交叠体积 + 15 轴 SAT + 完整核验器）**：

| 案例 ID（角色） | 目标连杆（盒保守性） | 障碍世界 AABB 尺寸 (mm) | OBB 精确交叠体积 (mm³) | OBB SAT 分离 (mm) | 全 170 球最小净空 (mm) | 仅入 ESDF 核验器裁决 (`static_declared` / `require_sensor`) | 同障碍入 `static_fixture` 裁决 (`static_declared`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `finger_corner_thin_plate_miss`（漏碰反例） | `xarm_left_finger` (`convexHull` 含盒保守性) | 22×4×22 | **4.2245** | **-1.6166** | **+3.0438** | `LIMITED_OFFLINE_PASS` / `INSUFFICIENT_EVIDENCE` (后臂图外) | **`CONFIRMED_CONFLICT`**（OBB 拦截） |
| `wrist_corner_neighbor_miss`（漏碰反例） | `xarm_link6` (`convexHull` 含多件盒保守性) | 22×22×22 | **24.0548** | **-2.8867** | **+4.9099** | `LIMITED_OFFLINE_PASS` / `INSUFFICIENT_EVIDENCE` (后臂图外) | **`CONFIRMED_CONFLICT`**（OBB 拦截） |
| `base_exact_cube_corner_miss`（零盒保守性反例） | `base_footprint/mesh_0/box` (**原生 `Cube` 零保守性**) | 40×40×40 | **7137.0945** | **-5.8340** | **+5.6834** | **`LIMITED_OFFLINE_PASS` / `LIMITED_OFFLINE_PASS`** (全覆 ESDF) | **`LIMITED_OFFLINE_PASS`**（静态循环跳过 `base` 仍漏检!） |
| `finger_clearly_intersecting_control`（明确相交） | `xarm_left_finger` | 22×22×22 | 192.4411 | -5.7737 | -4.1562 | `CONFIRMED_CONFLICT` / `CONFIRMED_CONFLICT` | `CONFIRMED_CONFLICT` |
| `finger_clearly_separated_control`（明确分离） | `xarm_left_finger` | 22×22×22 | 0.0000 | +13.1761 | +25.8438 | `LIMITED_OFFLINE_PASS` / `INSUFFICIENT_EVIDENCE` | `LIMITED_OFFLINE_PASS` |

> 说明：对 `xarm_left_finger` 与 `xarm_link6`，正体积 OBB 交叠证明**球模型相对参考 OBB 存在漏碰风险且 ESDF 球检查无法防护该区域**，但因二者为 `convexHull` 网格缓存盒，不能仅凭盒角交叠直接宣称发生真实物理网格穿透；而 `base_footprint/mesh_0/box` 为原生 `Cube`，其 `7137.09 mm³` 交叠即为真实物理盒穿透且被 ESDF 与静态 OBB 双重漏检。

### 表 2（19B）：0038 轨迹（B2 图）逐连杆图外/图内安全证据拆分与最小解析对照

固定 61 航点轨迹 `0038` 与冻结 B2 图（默认连续细分产生 `152` 个样本，共 `152 × 170 = 25,840` 次球体积核验，与 `verify_pregrasp_trajectory` 分部位计数逐项 100% 吻合）。图外三项严格互斥且之和等于 `vol_out_of_bounds`，绝不与图内未知合并：

| 连杆（球数） | 总检查数 | 球心在图外 | 球心在图内但原始球越界 | 仅扫掠膨胀越界 | 图外合计（独立越界球） | 图内未知（独立球） | 图内不一致 | 图外∩未知重叠 | 已知自由 | 首个越界样本/球 | 最大扫掠越界 (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_footprint` (34) | 5168 | 5168 | 0 | 0 | 5168 (34/34) | 0 (0) | 0 | 0 | 0 | `samp=0, wp=0, sph=0 (-x,-z)` | 634.1 |
| `xarm_link1` (12) | 1824 | 1824 | 0 | 0 | 1824 (12/12) | 0 (0) | 0 | 0 | 0 | `samp=0, wp=0, sph=34 (-x,-z)` | 372.1 |
| `xarm_link2` (20) | 3040 | 3040 | 0 | 0 | 3040 (20/20) | 0 (0) | 0 | 0 | 0 | `samp=0, wp=0, sph=46 (-x)` | 496.0 |
| `xarm_link3` (12) | 1824 | 1824 | 0 | 0 | 1824 (12/12) | 0 (0) | 0 | 0 | 0 | `samp=0, wp=0, sph=66 (-x)` | 442.7 |
| `xarm_link4` (12) | 1824 | 1213 | **109** | **6** | 1328 (12/12) | 780 (8) | 0 | **284** | 0 | `samp=0, wp=0, sph=78 (-x)` | 224.0 |
| `xarm_link5` (12) | 1824 | 505 | **163** | **7** | 675 (12/12) | 1575 (12) | 0 | **426** | 0 | `samp=0, wp=0, sph=90 (-x)` | 98.7 |
| `xarm_link6` (36) | 5472 | 0 | 0 | 0 | 0 (0/36) | 4428 (36) | 499 | 0 | 774 | 无 | 0.0 |
| `xarm_left_finger` (16) | 2432 | 0 | 0 | 0 | 0 (0/16) | 1450 (16) | 468 | 0 | 536 | 无 | 0.0 |
| `xarm_right_finger` (16) | 2432 | 0 | 0 | 0 | 0 (0/16) | 825 (16) | 79 | 0 | 1528 | 无 | 0.0 |
| **全机器人合计 (170)** | **25840** | **13574** | **272** | **13** | **13859 (102/170)** | **9058 (88)** | **1046** | **710** | **2838** | `samp=0, sph=0` | **634.1** |

- **同输入双策略核查（0038 B2）**：`require_sensor_evidence` 与 `static_fixture_only_declared` 均输出 `overall_status = INSUFFICIENT_EVIDENCE`（`allow_offline_pregrasp_pass = False`），`evidence_subcategories` 均保留 `['map_distance_inconsistency', 'in_bounds_unknown_voxels', 'rear_arm_or_base_out_of_local_grid']`，因为 `link6`/双指在图内仍存在大量未知与不一致体素（首个缺证据球为 `link5` `sph=92`，首个任务区缺证据球为 `xarm_left_finger` `sph=138` `mixed_trilinear_unknown_corner`）。
- **19B 局部图外最小解析对照（固定 `wp=0` 静止 2 航点=3 连续样本，局部图边界同 C06 B2）**：

| 对照案例（图外障碍属性） | 评估端真值（仅评估，绝不入在线） | 静态 OBB 违规数 | 真实 B2 图 (`require_sensor` / `static_declared`) | 清洁局部图 (`require_sensor` / `static_declared`) | 关键结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **C1 已知静态障穿透底盘**（已入 `static_fixture`） | 物理碰撞（`base=-112.1 mm`, `arm=+137.0 mm`） | **0 / 3 漏检** | `INSUFFICIENT` / `INSUFFICIENT`（被图内未知掩盖） | `INSUFFICIENT` / **`LIMITED_OFFLINE_PASS` (误放行!)** | 实证静态循环跳过 `group='base'`，导致已知静态障碍撞底盘未被拦截 |
| **C2 已知静态障穿透后臂**（已入 `static_fixture`） | 物理碰撞（`arm=-139.8 mm`, `base=+198.9 mm`） | **3 / 3 检出** | **`CONFIRMED_CONFLICT`** / **`CONFIRMED_CONFLICT`** | **`CONFIRMED_CONFLICT`** / **`CONFIRMED_CONFLICT`** | 后臂 `group='arm'` 正常走静态 OBB 拦截，即使图内存在未知仍优先报冲突 |
| **C3 已知静态障远离对照**（已入 `static_fixture`） | 物理无碰（`min=+1419.3 mm`） | 0 / 3 | `INSUFFICIENT` / `INSUFFICIENT` | `INSUFFICIENT` / `LIMITED_OFFLINE_PASS` | 清洁局部图下清晰分离两种图外策略的放行口径 |
| **C4 未建模障穿透后臂**（仅评估可见，在线输入同 C3） | 物理碰撞（`arm=-139.8 mm`） | 0 / 3 | 与 C3 逐字节一致 | `INSUFFICIENT` / **`LIMITED_OFFLINE_PASS` (误放行!)** | 在线输入 SHA-256 与 C3 完全一致，图外未建模障碍不可区分 |
| **C5 未建模障穿透底盘**（仅评估可见，在线输入同 C3） | 物理碰撞（`base=-112.1 mm`） | 0 / 3 | 与 C3 逐字节一致 | `INSUFFICIENT` / **`LIMITED_OFFLINE_PASS` (误放行!)** | 与 C3 不可区分，实证无全向传感时 `static_declared` 存在真实漏碰风险 |

### 可视化结果

四联图见 `generated/experiments/exp19_geometry_precheck/20261224_144000_exp19_geometry_precheck/viz/exp19_geometry_and_oob_precheck.png`（已目视核查无遮挡、无乱码）：Panel A 对比各子形状仅本连杆球 vs 全 170 球最大正间隙（含底盘轮子真实圆柱对照）；Panel B 展示左夹指外角几何截面与 3D 反例实测数值；Panel C 展示 `0038` B2 逐连杆互斥图外/图内状态拆分与独立越界球数；Panel D 展示 C1–C5 图外解析对照矩阵并红框标出 `static_declared` 误放项。

## 复现命令与原始证据

一键 CPU 复现命令、定向测试与清单校验见 [`launch/experiments/exp19_geometry_precheck/COMMAND.md`](../../../../launch/experiments/exp19_geometry_precheck/COMMAND.md)：

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator && \
python3 -O -B launch/experiments/exp19_geometry_precheck/run_exp19_geometry_precheck.py \
  --out-dir generated/experiments/exp19_geometry_precheck/20261224_144000_exp19_geometry_precheck
```

- **新增实验脚本与测试（均在 `launch/experiments/exp19_geometry_precheck/` 下，零共享源码改动）**：
  - [`run_exp19_geometry_precheck.py`](../../../../launch/experiments/exp19_geometry_precheck/run_exp19_geometry_precheck.py)
  - [`test_exp19_geometry_precheck.py`](../../../../launch/experiments/exp19_geometry_precheck/test_exp19_geometry_precheck.py)（`python3 -O -B -m unittest -v` 4/4 通过）
  - [`COMMAND.md`](../../../../launch/experiments/exp19_geometry_precheck/COMMAND.md)
- **原始归档目录**：`generated/experiments/exp19_geometry_precheck/20261224_144000_exp19_geometry_precheck/`
  - `input_manifest.json`（冻结输入文件 SHA-256、`exp17` 清单校验、零 `exp18` 隔离声明）
  - `19a_collision_sphere_fidelity.json`（170 球清册、9 组 `wp×gap` FK 与确定性覆盖、底盘 6 子形状及真实圆柱审计、Codex 探针复算）
  - `19a_miss_collision_counterexamples.json`（5 组最小可重放反例与对照完整坐标、交叠体积、SAT 与双通道核验裁决）
  - `19b_outside_grid_safety_audit.json`（逐连杆/部位互斥图外与图内拆解、双策略对比、真实覆盖矩阵与 15/36 自碰配对表）
  - `19b_analytical_controls.json`（真实 B2 与清洁图 × C1–C5 × 双策略共 20 项完整分支对照与输入哈希）
  - `viz/exp19_geometry_and_oob_precheck.png`（四联可视化图）
  - `output_manifest.json`、`manifest.sha256`（7 个产物文件 SHA-256 校验通过）

## 复核状态与遗留问题

- **当前状态**：`待复核`（停止等待 Codex 独立技术复核；未登记 `docs/experiments/platform/README.md`，保持 `exp18` 第三轮已交付清单不变）。
- **已保留待评审问题（本轮按要求未实施修复）**：
  1. `pregrasp_safety_verifier.py:906-908` 与 `usd_collision_validator.py:420,467-469` 静态结构检查跳过 `group == 'base'`，致使 `static_fixture_only_declared` 存在已知静态障碍撞底盘漏检风险。
  2. `RobotSphereKinematicsModel` 对平行双指采用 `0.0 mm` 缓冲而对非手指采用 `+2.0 mm` 缓冲（且与 cuRobo 全局 `2.0 mm` 缓冲配置不一致），同时面鞍点/棱中点球隙普遍高于 8 角点（指 `6.17 mm`、腕 `13.88 mm`、底盘 `Cube` `53.41 mm`、真圆柱轮缘 `53.15 mm`）。
  3. 仅依赖腕部局部 ESDF（`0.80×0.80×0.60 m`）时，`base` 与 `link1..3` 100% 处于图外且无法区分图外未建模障碍，后续正式 `exp19` 对照前需经 Codex 评审确认几何修复与全向证据方案。
