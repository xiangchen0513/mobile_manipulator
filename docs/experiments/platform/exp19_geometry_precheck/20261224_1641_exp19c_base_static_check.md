# exp19 底盘静态碰撞补查与物理盒/插值域边缘带复算

2026-12-24 · platform · exp19_geometry_precheck · Q2 · Q12 · 待复核

## 结论与边界

本补充验证严格在 `exp18` 第四轮归档冻结后纯 CPU 独立执行：仅只读 `exp17` 冻结 `17b`（B2 `C06 0038`）、`exp19` 冻结反例（`20261224_144000_exp19_geometry_precheck`）、公共源码与冻结几何资产；零 `exp18` 读取或导入；零公共源码、公共核验器、碰撞球或共享索引修改（本报告单独归档，暂不改 `docs/experiments/platform/README.md`）；已将 `exp19` 写盘命令改为自动新建时间戳目录并拒绝覆盖已有非空归档。全程保持 `eligible_for_physical_submission = False`。

1. **实验侧显式底盘静态补查已能在固定底盘位姿下拦住已知静态障碍（保持 2.0 mm 静态门限与单调否决原则）**：
   - 在公共默认策略（`require_sensor_evidence`）与原 `exp17` 预测目标代理（`predicted_target_proxy`）下，精确复现了底盘原生 `Cube` (`mesh_0/box`) 角部 **`-5.8340 mm`** OBB 穿透、全机器人 170 球净空 **`+5.6835 mm`** 与全覆盖 20 mm 合成网格 `8` 个负格点；原公共核验器放行 `LIMITED_OFFLINE_PASS`，叠加实验侧显式 `base`（6 子形状）静态检查后单调否决为 **`CONFIRMED_CONFLICT`**。
   - 在图外已知静态障碍穿底盘（`-112.136 mm`）场景中，无论清洁局部图（`static_declared` 原误放 `LIMITED_OFFLINE_PASS`、`require_sensor` 原报 `INSUFFICIENT_EVIDENCE`）还是真实 B2 图（原被图内未知掩盖），补查均将其否决为 **`CONFIRMED_CONFLICT`** 且完整保留原未知/不一致子类别。
   - 严格单调性已验证：后臂阳性保持 `CONFIRMED_CONFLICT`，远离阴性（`require_sensor`）与原始 61 航点 `0038`（双策略下 6 个底盘形状对 37 个货架静态结构均 `≥ 312.98 mm` 通过）均**严格保留原 `INSUFFICIENT_EVIDENCE` 与全部未知项**，地图哈希失配保持 `INPUT_INVALID`，绝不把任何非通过态提升为通过。
2. **明确未解决的边界（不夸大修复层级）**：
   - **仅修复至实验侧固定底盘已知静态结构层**（未修改公共 `pregrasp_safety_verifier.py` 源码，不覆盖移动底盘轨迹）；
   - **仅 ESDF 可见障碍（未列入 `static_fixture`）仍漏检（`UNRESOLVED_ESDF_ONLY_SPHERE_UNDERCOVERAGE`）**：同一底盘 `Cube` 角部障碍仅存在于 ESDF 时，170 球净空仍为 `+5.6835 mm`，原核验器与静态补查均输出 `LIMITED_OFFLINE_PASS`；
   - **图外未建模障碍（仅评估端可见）不可区分**：在线输入 SHA-256 与远离对照逐字节一致，在 `require_sensor_evidence` 下仅靠图外拒放保底（未识别碰撞），在 `static_fixture_only_declared` 下仍误放 `LIMITED_OFFLINE_PASS`，静态补查不能替代图外全向传感。
3. **局部图物理盒边界与三线性插值域边缘带精确复算一致**：在 `0038`（152 连续样本、`25,840` 球检查）上，两种口径得到完全相同的越界并集 **`13,859` 次（`102` 个独立球）**，差异恰好为 **`95` 次 5 mm 边缘带检查**（`xarm_link5` 66 次 + `xarm_link4` 29 次），且因全机器人最小球半径 `7.982 mm > 5.0 mm`，这 95 次球体亦 100% 越出物理盒，绝不可计为已知自由。

## 问题、对照与判据

1. **显式底盘静态补查与单调否决**：在不改公共 `pregrasp_safety_verifier.py` 前提下，于 `launch/experiments/exp19_geometry_precheck/run_exp19c_base_static_check.py` 实现 `check_fixed_base_static_obstacles()` 与 `merge_verifier_with_base_static_check()`，复用 `UsdCollisionValidator.from_observed_scene`（保留无动态真值泄漏检查）对固定 `base_pose_w` 下的全部 6 个 `group=='base'` 子形状执行 15 轴 OBB SAT 检查（门限 `2.0 mm`），并与原公共核验结果做单调合并（只允许否决或保留原态）。
2. **13 组覆盖与边界对照**：覆盖原生 `Cube` 穿透、图外已知障碍穿底盘（清洁图双策略 + 真实 B2 图）、后臂阳性、远离阴性（双策略）、仅 ESDF 可见底盘 `Cube`、仅评估端可见图外障碍（双策略，核验在线输入 SHA-256 零泄漏）、原始 61 航点 `0038` 真实 B2 双策略，以及 `INPUT_INVALID` 单调性守卫。
3. **双口径图外统计勘误复算**：同步计算三线性可插值域（`half_span - 0.5*vs = [0.395, 0.395, 0.295] m`）与统一物理盒边界（`half_span = [0.400, 0.400, 0.300] m`）下的三项互斥分解及 5 mm 边缘带差集。

## 配置、版本、数据划分与预算

- **基线与隔离**：分支 `research/active-view-ppo`，`HEAD = 6839a1d`；纯 CPU 单次执行约 `6 s`；零 `exp18` 导入/读取；只读清单同时校验 `exp17/manifest.sha256` 与 `exp19/20261224_144000_exp19_geometry_precheck/manifest.sha256`。
- **关键参数**：`PregraspSafetyVerifierConfig` 默认 `static_clearance_m = 0.002`（`2.0 mm`）、`collision_sphere_buffer_m = 0.002`、默认 `predicted_target_proxy`（`sha256 = c049825eddf2d2dca81cdddf2ca300bf93579595ce82d395111e57b621f368d6`）、`pregrasp_opening_m = 0.05745 m`。

## 样本、分母、结果与异常

### 1. 六个 `base_footprint` 子形状参与明细与保守性声明

| 子形状路径（全部 6/6 参与，固定 `base_pose_w`） | USD 类型 / 近似 | S1（底盘 `Cube` 障碍）净空 (mm) | S7a（0038 原始 37 静障）净空 (mm) / 最近静态结构 | 盒近似保守性说明 |
| :--- | :--- | :---: | :---: | :--- |
| `/World/Robot/base_footprint/collisions` | `Xform` / `convexHull` (`mid360+link_base`) | +111.8643 | +312.9770 (`Shelf/Floor`) | 合并双零件为单 OBB，含零件间空腔保守性 |
| `/World/Robot/base_footprint/collisions/mesh_0/box` | **`Cube`** / 无近似 | **`-5.8340` (违约)** | +373.0185 (`Shelf/Foot_FL`) | **零参考盒保守性**，穿透即真实物理盒穿透 |
| `/World/Robot/base_footprint/collisions/mesh_1/cylinder` | `Cylinder` / 外接 32 边形盒 | +305.2274 | +716.3085 (`Shelf/Foot_FL`) | XZ 盒角超出真实圆柱 (`R=75.30 mm`) `31.71 mm`，须注明保守性 |
| `/World/Robot/base_footprint/collisions/mesh_2/cylinder` | `Cylinder` / 外接 32 边形盒 | +392.8643 | +716.7187 (`Shelf/Foot_FL`) | 同上（轮子包围盒保守性） |
| `/World/Robot/base_footprint/collisions/mesh_3/cylinder` | `Cylinder` / 外接 32 边形盒 | +3.1014 | +344.3087 (`Shelf/Foot_FL`) | 同上（轮子包围盒保守性） |
| `/World/Robot/base_footprint/collisions/mesh_4/cylinder` | `Cylinder` / 外接 32 边形盒 | +392.8643 | +344.9484 (`Shelf/Foot_FR`) | 同上（轮子包围盒保守性） |

### 2. 前后裁决对照表（全部 13 组场景，`eligible_for_physical_submission = False`）

| 场景 ID（策略） | 评估真值（仅评估） | 原公共核验裁决 | 显式底盘静态补查 (最小净空 mm) | 单调合并后裁决 | 状态与未解决标注 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `S1_base_exact_cube_known_static` (`require_sensor`) | 真碰 (`-5.834 mm`) | `LIMITED_OFFLINE_PASS` | **FAIL (`-5.834`)** | **`CONFIRMED_CONFLICT`** | 已于实验侧静态层拦截 |
| `S2a_oob_known_static_hit_base` (清洁图 `static_declared`) | 真碰 (`-112.136 mm`) | `LIMITED_OFFLINE_PASS` | **FAIL (`-112.136`)** | **`CONFIRMED_CONFLICT`** | 否决图外静态误放 |
| `S2b_oob_known_static_hit_base` (清洁图 `require_sensor`) | 真碰 (`-112.136 mm`) | `INSUFFICIENT_EVIDENCE` | **FAIL (`-112.136`)** | **`CONFIRMED_CONFLICT`** | 检出底盘冲突并保留图外项 |
| `S2c_oob_known_static_hit_base` (真实 B2 `require_sensor`) | 真碰 (`-112.136 mm`) | `INSUFFICIENT_EVIDENCE` | **FAIL (`-112.136`)** | **`CONFIRMED_CONFLICT`** | 保留真实 B2 全部未知项 |
| `S3_oob_known_static_hit_rear_arm` (`require_sensor`) | 真碰 (`arm=-139.8 mm`) | `CONFIRMED_CONFLICT` | PASS (`+198.943`) | **`CONFIRMED_CONFLICT`** | 后臂阳性，不降级 |
| `S4a_oob_known_static_far_away` (清洁图 `require_sensor`) | 无碰 (`+1419.3 mm`) | `INSUFFICIENT_EVIDENCE` | PASS (`+312.977`) | **`INSUFFICIENT_EVIDENCE`** | 远离阴性，绝不提升为通过 |
| `S4b_oob_known_static_far_away` (清洁图 `static_declared`) | 无碰 (`+1419.3 mm`) | `LIMITED_OFFLINE_PASS` | PASS (`+312.977`) | `LIMITED_OFFLINE_PASS` | 保留原态（不可物理提交） |
| `S5_esdf_only_base_cube_not_in_static` (`require_sensor`) | 真碰 (`-5.834 mm`) | `LIMITED_OFFLINE_PASS` | PASS (无静障输入) | **`LIMITED_OFFLINE_PASS`** | **未解决**：仅 ESDF 球模型欠覆盖 |
| `S6a_eval_only_unmodeled_hit_base` (清洁图 `require_sensor`) | 真碰 (`-112.136 mm`) | `INSUFFICIENT_EVIDENCE` | PASS (`+312.977`) | **`INSUFFICIENT_EVIDENCE`** | 在线输入同 S4a；靠拒放保底未检出 |
| `S6b_eval_only_unmodeled_hit_base` (清洁图 `static_declared`) | 真碰 (`-112.136 mm`) | `LIMITED_OFFLINE_PASS` | PASS (`+312.977`) | **`LIMITED_OFFLINE_PASS`** | **未解决**：在线输入同 S4b，无全向传感 |
| `S7a_real_0038_b2_61wp` (真实 B2 `require_sensor`) | — | `INSUFFICIENT_EVIDENCE` | PASS (`+312.977`) | **`INSUFFICIENT_EVIDENCE`** | 6 底盘形全过，严格保留未知 |
| `S7b_real_0038_b2_61wp` (真实 B2 `static_declared`) | — | `INSUFFICIENT_EVIDENCE` | PASS (`+312.977`) | **`INSUFFICIENT_EVIDENCE`** | 6 底盘形全过，严格保留未知 |
| `S8_input_invalid_monotonicity_guard` (`static_declared`) | — | `INPUT_INVALID` | PASS (`+312.977`) | **`INPUT_INVALID`** | 单调守卫：绝不提升无效输入 |

### 3. 物理盒边界与三线性插值域边缘带复算（0038 轨迹，152 样本 × 170 球 = 25,840 检查）

| 边界定义 | 球心越界 | 仅原始球越界 | 仅扫掠膨胀越界 | 越界并集 | 独立越界球数 | 5 mm 边缘带差集（不可计自由） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 口径 1：球心用可插值域（`half_span - 5 mm`），球体用物理盒（与原核验器一致） | **13,574** | **272** | **13** | **13,859** | **102** | — |
| 口径 2：球心与球体均用物理盒（`half_span = [0.4, 0.4, 0.3] m`） | **13,479** | **367** | **13** | **13,859** | **102** | **`95`**（`xarm_link5`: 66, `xarm_link4`: 29；100% 原始球越出物理盒） |

## 复现命令与原始证据

完整复现命令与防覆写说明见 [`launch/experiments/exp19_geometry_precheck/COMMAND.md`](../../../../launch/experiments/exp19_geometry_precheck/COMMAND.md)：

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator && \
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -O -B \
  launch/experiments/exp19_geometry_precheck/run_exp19c_base_static_check.py
```

- **新增/更新文件（全部限于 `launch/experiments/exp19_geometry_precheck/` 与本独立报告）**：
  - 新增：[`run_exp19c_base_static_check.py`](../../../../launch/experiments/exp19_geometry_precheck/run_exp19c_base_static_check.py)、[`test_exp19c_base_static_check.py`](../../../../launch/experiments/exp19_geometry_precheck/test_exp19c_base_static_check.py)（`-O -B` 下 7/7 测试通过）
  - 更新：[`COMMAND.md`](../../../../launch/experiments/exp19_geometry_precheck/COMMAND.md)（改用自动新目录）、[`run_exp19_geometry_precheck.py`](../../../../launch/experiments/exp19_geometry_precheck/run_exp19_geometry_precheck.py)（仅增加非空目录拒绝覆写保护与 `/tmp` 路径兼容）
- **原始归档目录**：`generated/experiments/exp19_geometry_precheck/20261224_164000_exp19c_base_static_check/`
  - `input_manifest.json`、`19c_base_static_check_report.json`、`19c_boundary_and_shell_audit.json`、`output_manifest.json`、`manifest.sha256`

## 复核状态与遗留问题

- **当前状态**：`待复核`（独立归档，暂不修改共享索引，停止等待 Codex 独立技术复核）。
- **遗留问题**：公共 `pregrasp_safety_verifier.py` 源码本身尚未改写；仅 ESDF 可见的底盘 `Cube`/轮子及夹指/腕部球欠覆盖（S5）与图外未建模障碍传感盲区（S6b）仍待后续经 Codex 评审后在公共核验器、碰撞球模型及底盘级传感层系统解决。
