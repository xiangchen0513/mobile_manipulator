# exp19D 固定底盘外碰与机械臂自碰归因修正

2026-12-24 · platform · exp19_geometry_precheck · Q2 · Q12 · 待复核

## 结论与边界

本轮纯 CPU 离线验证在严格不修改公共源码（`mobile_manipulator/` 零改动）、不触碰 `exp18` 数据或代码、保留 `exp19C` 旧函数可复现性的前提下，于 `launch/experiments/exp19_geometry_precheck/` 下新增归因分离补查脚本与定向测试，彻底修正 [Codex 第四轮独立复核](../../../reviews/2026-12/20261224_1649_exp18_r4_exp19c.md) 发现的“机械臂自碰被误归因至底盘外部静障碰撞”问题。全程保持 `eligible_for_physical_submission = False`：

1. **复现并修正 Codex 自碰误归因反例**：保持 `exp17 0038` 原站位 `(0.28, 0.0, 0.0)`、原开度 `57.45 mm` 与 37 个静态结构不变，在舒适限位内反例关节角 `q_self_ce`（最小舒适余量 `29.1737°`，`xarm_joint2`）上：
   - **旧 `exp19C` 函数复现**：6 个 `base_footprint` 子形状对外违规为 `0`（最近净空 `+312.9770 mm`），但因 `check_path(..., check_groups=('base',))` 将不受 `check_groups` 限制的自碰（左指 vs `/World/Robot/base_footprint/collisions`，`-23.8622 mm`）并入 `path_res.valid`，旧函数误报 `base_static_ok = False` 且旧合并器额外写入 `base_static_fixture_collision`。
   - **新 `exp19D` 分离补查**：严格拆分 `base_external`（纯依赖固定 `base_pose_w` 与已知静态结构，数学上与 `q_arm` 和夹爪开度无关）、`arm_self`（以空场景调用公开 `UsdCollisionValidator.check_path` 100% 保留原自碰判据、最近对与原因，绝不靠去掉自碰消除误报）与 `combined_veto`。新结果在 `Q01` 上报告 `base_external_ok = True (+312.9770 mm, 0 违规)`、`arm_self_ok = False (-23.8622 mm)`，总拒绝 **`CONFIRMED_CONFLICT`** 保持不变，冲突原因严格仅含 `['self_collision']`，彻底消除 `base_static_fixture_collision` 污染。
2. **2×2 四格对照与臂姿不变性全部通过**：在 `外部穿透(有/无) × 自碰(有/无)` 四格及真实 B2 / 原生 Cube 双冲突附加组上，静态环境不变时 `base_external` 完整结果在原 `q0` 与反例 `q_self_ce` 之间逐项严格一致；双冲突格（`Q11`）同时独立保留 `base_external_static_collision` 与 `arm_self_collision`，不互相遮盖。
3. **原始 13 组场景回归与未解决缺口保持诚实**：`S1`（原生 Cube `-5.8340 mm`）与 `S2a/b/c`（图外已知静障穿底盘 `-112.1360 mm`）仍稳定拦截为 `CONFIRMED_CONFLICT`；`S5`（仅 ESDF 底盘 Cube）显式声明 `static_check_scope = "no_static_fixtures_provided"`、`covers_unknown_space = False` 并保持标为 `UNRESOLVED_ESDF_ONLY_SPHERE_UNDERCOVERAGE`；`S6b` 保持标为 `UNRESOLVED_UNMODELED_OOB_NO_OMNIDIRECTIONAL_SENSOR`；`S8/S8b` 验证 `INPUT_INVALID` 即使在双冲突下仍绝对优先；零样本由拒绝放宽为允许。
4. **未合入公共核验器**：本轮仅完成实验侧分离验证并列出未来接入公共 `pregrasp_safety_verifier.py` 所需的最小改动清单，未改动公共源码；禁止据此执行物理抓取。

## 问题、对照与判据

1. **误归因根因**：[run_exp19c_base_static_check.py](../../../../launch/experiments/exp19_geometry_precheck/run_exp19c_base_static_check.py) 第 159 行将公开 `UsdCollisionValidator.check_path(..., check_groups=('base',))` 的 `path_res.valid` 并入 `base_static_ok`，而公共 `check_path` 的自碰检查不受 `check_groups` 限制且当外碰与自碰并存时 `reason` 会优先覆盖自碰原因。
2. **分离设计**：在 [run_exp19d_base_attribution_fix.py](../../../../launch/experiments/exp19_geometry_precheck/run_exp19d_base_attribution_fix.py) 中新增 `check_fixed_base_external_static_only`（6 个 `base_footprint` 子形状、2.0 mm 门限、独立于 `q_arm`，仅与 `check_path` 的 `min_external_clearance_m` / `closest_external_pair` 交叉校验，未提供静态障碍时显式声明检查范围）、`check_arm_self_collision_only`（空静态场景调用公开 `check_path` 原样保留自碰判据、最近对与原因）及单调合并器 `merge_verifier_with_separated_check`。
3. **对照与不变量**：2×2 四格对照 + 真实 B2 反例 + 原生 Cube 双冲突 + 原 13 组 `exp19C` 场景 + `S8b` 双冲突下 `INPUT_INVALID` 优先守卫，在 `python3 -O -B` 下通过运行时硬检验。

## 配置、版本、数据划分与预算

- **基线与隔离**：分支 `research/active-view-ppo`，`HEAD = 6839a1d`；纯 CPU 离线（`CUDA_VISIBLE_DEVICES=""`，零 Isaac、零 GPU）；零 `exp18` 读取或导入（定向 AST 测试锁死）；自动新建时间戳目录 `20261224_165848_exp19d_base_attribution_fix` 并拒绝覆盖非空目录。
- **冻结输入校验**：`exp17/manifest.sha256`、`exp19/20261224_144000_exp19_geometry_precheck/manifest.sha256` 与 `exp19/20261224_164000_exp19c_base_static_check/manifest.sha256` 全部通过。
- **固定场景参数**：`base_pose_w = (0.28, 0.0, 0.0)`、`pregrasp_opening_m = 0.05745 m`、37 个已知静态结构、`static_clearance_m = 2.0 mm`、`self_clearance_m = 3.0 mm`、原 `q0`（最小舒适余量 `20.1140°`）与 Codex 反例 `q_self_ce = [0.129401849, 0.538019702, -1.140624484, -0.196062899, 1.920113203, -1.394980571]` rad（最小舒适余量 `29.1737°`）。

## 样本、分母、结果与异常

### 1. 2×2 四格对照与附加控制组（前后归因对照表）

| 场景 ID（策略） | 外部穿透 × 自碰 | 原公共核验裁决 / 冲突类 | 旧 `exp19C` (`base_ok` / 合并冲突类) | 新 `exp19D` 底盘外部 (`ok` / 净空 mm) | 新 `exp19D` 机械臂自碰 (`ok` / 净空 mm / 最近对) | 新 `exp19D` 合并裁决 / 冲突类 |
| :--- | :---: | :--- | :--- | :---: | :--- | :--- |
| `Q00` (清洁图 `static_declared`) | 无 × 无 (`q0`) | `LIMITED_OFFLINE_PASS` / `[]` | `True` / `[]` | `True` (`+312.977`) | `True` (`+215.704`, `link6↔link3`) | `LIMITED_OFFLINE_PASS` / `[]` |
| **`Q01` (清洁图 `static_declared`)** | **无 × 有 (`q_self_ce`)** | `CONFIRMED_CONFLICT` / `['self_collision']` | **`False` / `['self_collision', 'base_static_fixture_collision']`（误归因）** | **`True` (`+312.977`, 0 违规)** | **`False` (`-23.862`, `left_finger↔base_footprint/collisions`)** | **`CONFIRMED_CONFLICT` / `['self_collision']`** |
| `Q10` (清洁图 `static_declared`) | 有 (`-112.136`) × 无 (`q0`) | `LIMITED_OFFLINE_PASS` / `[]` | `False` / `['base_static_fixture_collision']` | `False` (`-112.136`) | `True` (`+215.704`, `link6↔link3`) | `CONFIRMED_CONFLICT` / `['base_static_fixture_collision']` |
| `Q11` (清洁图 `static_declared`) | 有 (`-112.136`) × 有 (`q_self_ce`) | `CONFIRMED_CONFLICT` / `['self_collision']` | `False` / `['self_collision', 'base_static_fixture_collision']` | `False` (`-112.136`) | `False` (`-23.862`, `left_finger↔base_footprint/collisions`) | `CONFIRMED_CONFLICT` / `['self_collision', 'base_static_fixture_collision']` |
| `Q01_real_b2` (真实 B2 `require_sensor`) | 无 × 有 (`q_self_ce`) | `CONFIRMED_CONFLICT` / `['self_collision']` | `False` / 误加 `base_static_fixture_collision` | **`True` (`+312.977`)** | **`False` (`-23.862`)** | **`CONFIRMED_CONFLICT` / `['self_collision']`（保留未知）** |
| `Q11_cube` (全覆盖图 `require_sensor`) | 有 Cube (`-5.834`) × 有 (`q_self_ce`) | `CONFIRMED_CONFLICT` / `['self_collision']` | `False` / 双项 | `False` (`-5.834`) | `False` (`-23.862`) | `CONFIRMED_CONFLICT` / `['self_collision', 'base_static_fixture_collision']` |

> 臂姿不变性核验：`Q00` 与 `Q01`（无外部底盘穿透）以及 `Q10` 与 `Q11`（有外部底盘穿透）的 `base_external` 完整字典均严格相等（`True / True`）。

### 2. 原始 13 组 `exp19C` 场景及 `INPUT_INVALID` 优先守卫回归表

| 场景 ID | 原公共核验 | 旧 `exp19C` | 新 `exp19D` 合并裁决 | 底盘外部 / 检查范围 / 自碰 | 合并冲突类 / 缺口标注 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `S1` (原生 Cube 入静障) | `LIMITED_OFFLINE_PASS` | `CONFIRMED_CONFLICT` | **`CONFIRMED_CONFLICT`** | `False (-5.834)` / 已知静障 / `True` | `['base_static_fixture_collision']` |
| `S2a / S2b / S2c` (图外静障穿底盘) | `PASS / INSUF / INSUF` | `CONFIRMED_CONFLICT` | **`CONFIRMED_CONFLICT`** | `False (-112.136)` / 已知静障 / `True` | `['base_static_fixture_collision']`（保留 B2 未知） |
| `S3` (后臂阳性对照) | `CONFIRMED_CONFLICT` | `CONFIRMED_CONFLICT` | **`CONFIRMED_CONFLICT`** | `True (+198.943)` / 已知静障 / `True` | `['static_fixture_collision']` |
| `S4a / S4b` (远离阴性对照) | `INSUF / PASS` | `INSUF / PASS` | **`INSUF / PASS`** | `True (+312.977)` / 已知静障 / `True` | `[]`（`S4a` 绝不提升） |
| **`S5` (仅 ESDF 底盘 Cube)** | `LIMITED_OFFLINE_PASS` | `LIMITED_OFFLINE_PASS` | **`LIMITED_OFFLINE_PASS`** | `True (None)` / **`no_static_fixtures_provided`** / `True` | **`UNRESOLVED_ESDF_ONLY_SPHERE_UNDERCOVERAGE`** |
| `S6a / S6b` (仅评估端图外底盘障碍) | `INSUF / PASS` | `INSUF / PASS` | **`INSUF / PASS`** | `True (+312.977)` / 已知静障 / `True` | `S6b`: **`UNRESOLVED_UNMODELED_OOB_NO_OMNIDIRECTIONAL_SENSOR`** |
| `S7a / S7b` (原始 61 航点 `0038` B2) | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | **`INSUFFICIENT_EVIDENCE`** | `True (+312.977)` / 已知静障 / `True` | `[]`（全 61 航点自碰通过，严格保留未知） |
| `S8 / S8b` (哈希失配 / 含双冲突) | `INPUT_INVALID` | `INPUT_INVALID` | **`INPUT_INVALID`** | `S8: T/T`, `S8b: F/F` | **`INPUT_INVALID` 绝对优先，零升级** |

### 3. 若将来接入公共核验器（`pregrasp_safety_verifier.py`）所需的最小改动清单（本轮未改公共代码）

1. **固定底盘外部静态检查置出采样循环**（[pregrasp_safety_verifier.py](../../../../mobile_manipulator/planning/pregrasp_safety_verifier.py#L884-L963)、[L1379-L1484](../../../../mobile_manipulator/planning/pregrasp_safety_verifier.py#L1379-L1484)）：保留逐采样点 `_check_static_and_self_single_config` 仅检查 `('arm', 'gripper')` 外部静障与机械臂自碰，在循环外对固定 `base_pose_w` 一次性检查全部 6 个 `base_footprint` 子形状相对 `static_boxes` 的 15 轴 OBB 净空（`2.0 mm` 门限），天然保证底盘外部结果不随臂姿变化且无重复开销。
2. **独立冲突字段与原因归因**（[L1337-L1484](../../../../mobile_manipulator/planning/pregrasp_safety_verifier.py#L1337-L1484)、[L1911-L1920](../../../../mobile_manipulator/planning/pregrasp_safety_verifier.py#L1911-L1920)）：增加 `base_static_fixture_collision` 冲突类与 `base_static_external_check` 报告块（含 6 子形状明细、最近对与轮子 OBB 保守性注记），与 `static_fixture_collision`（臂/指）及 `self_collision` 严格分离，绝不通过 `UsdCollisionValidator.check_path(...).valid` 混入自碰结论。
3. **显式范围与缺口声明**（[L1857-L1874](../../../../mobile_manipulator/planning/pregrasp_safety_verifier.py#L1857-L1874)）：`static_fixture_shapes` 为空时显式标注 `no_static_fixtures_provided`，保留“仅覆盖已知静态结构、不替代 ESDF 球模型完善（S5）与图外传感（S6b）”的边界声明。
4. **配套 `-O` 定向测试**：将 2×2 四格对照、臂姿不变性、原生 Cube `-5.834 mm` 拦截与 `S8b` 双冲突下 `INPUT_INVALID` 优先同步并入公共测试集。

## 复现命令与原始证据

完整复现命令见 [`launch/experiments/exp19_geometry_precheck/COMMAND.md`](../../../../launch/experiments/exp19_geometry_precheck/COMMAND.md)：

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator && \
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" python3 -O -B \
  launch/experiments/exp19_geometry_precheck/run_exp19d_base_attribution_fix.py && \
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" python3 -O -B -m unittest -v \
  launch/experiments/exp19_geometry_precheck/test_exp19_geometry_precheck.py \
  launch/experiments/exp19_geometry_precheck/test_exp19c_base_static_check.py \
  launch/experiments/exp19_geometry_precheck/test_exp19d_base_attribution_fix.py
```

- **本轮新增/修改文件（全部限于 `exp19` 专属目录，零公共源码改动）**：
  - 新增：[`run_exp19d_base_attribution_fix.py`](../../../../launch/experiments/exp19_geometry_precheck/run_exp19d_base_attribution_fix.py)、[`test_exp19d_base_attribution_fix.py`](../../../../launch/experiments/exp19_geometry_precheck/test_exp19d_base_attribution_fix.py)（`-O -B` 全套 `exp19` 定向测试 **10 / 10 OK**）
  - 更新：[`COMMAND.md`](../../../../launch/experiments/exp19_geometry_precheck/COMMAND.md)
- **全新冻结归档目录**：`generated/experiments/exp19_geometry_precheck/20261224_165848_exp19d_base_attribution_fix/`
  - `input_manifest.json`、`19d_base_attribution_fix_report.json`、`output_manifest.json`、`manifest.sha256`（SHA-256 全量通过）

## 复核状态与遗留问题

- **当前状态**：`待复核`（待两项任务全部完成后统一登记平台索引并等待 Codex 独立复核）。
- **遗留问题**：公共 `pregrasp_safety_verifier.py` 尚未合入上述最小改动；仅 ESDF 可见的底盘 `Cube`（`S5`）与图外未建模障碍（`S6b`）仍保持为未解决缺口，需在后续课题规划中结合碰撞球建模与传感配置一并决策。
