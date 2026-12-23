# 任务三专项诊断报告：夹爪物理能力审计、12 个 YCB 实时 PhysX 核查与控制变量滑脱根因分析

- **日期**：2026-12-17
- **遵循边界**：**未修改**冻结夹爪 `description/parallel_gripper.usda` 及默认 YCB 资产物理参数；所有质量、摩擦与速度梯度均在独立诊断脚本中以 `diagnostic_intervention` 运行期临时注入并在每组结束后自动还原，无物理作弊。
- **诊断脚本与原始数据**：
  - 脚本：[diagnose_gripper_capability_and_slip.py](../../../../launch/experiments/exp04_ycb_assets/diagnose_gripper_capability_and_slip.py)
  - 原始数据：`generated/experiments/exp04_ycb_assets/v01_task3_gripper_diag/diag_builtin_can.json`（内置规则罐体 18 组）、`diag_ycb_005_can.json`（YCB `005_tomato_soup_can` 18 组 + 12 个 YCB 资产全量 PhysX 实时审计）。

---

## 1. USD / 配置 / PhysX 运行时实际加载参数一致性核查

### 1.1 夹爪驱动、Mimic 与手指材质核查
| 检查项 | 配置文件 (`gripper.yaml` / `parallel_gripper.usda`) | PhysX 运行时实际读回值 | 一致性与发现 |
|---|---|---|---|
| 主驱动关节 `xarm_parallel_left_joint` | `K=2000, D=30, maxForce=10.0 N, maxVel=0.05 m/s, lim=[0, 0.043] m` | `K=2000.0, D=30.0, maxForce=10.0, maxVel=0.05, lim=[0.0, 0.043]` | **100% 一致**（主 Drive 总广义力上限） |
| 从动 Mimic 关节 `xarm_parallel_right_joint` | `PhysxMimicJointAPI:rotX (gearing=-1, offset=0)`，无独立 Drive | `K=0.0, D=0.0, maxForce=0.0, maxVel=0.05, lim=[0.0, 0.043]` | **100% 一致**；全 36 组闭合实测 `asym = 0.0 mm` |
| 左右夹指刚体质量 | `0.048304 kg` / 指 | `0.048304 kg` / 指（空载静止关节力 `0.475 N ≈ m·g`） | **100% 一致** |
| **左右夹指碰撞体材质绑定** | `parallel_shape`: **`material:binding = None`** | 继承 `/physicsScene/defaultMaterial`（**`static=0.5, dynamic=0.5, combine=average`**） | **关键发现**：手指未绑定防滑橡胶材质，将有效摩擦显著拉低 |

### 1.2 全部 12 个 YCB 资产与内置 `can` 运行时 PhysX 核查
- **12/12 YCB 资产加载质量与注册/官方测量值 100% 匹配**（`mass_match = True`：`009` 97 g → `021` 1131 g）；材质统一加载为 `[0.80, 0.75, 0.0]`；8 个凸体资产均为 `1` 个 `convexHull` 形状，4 个非凸/带肩资产（`006, 021, 024, 025`）均为 `32` 个 `convexDecomposition` 动态凸包形状。
- 内置规则 `can` 加载质量 `140.0 g`、材质 `[0.85, 0.80, 0.0]`、解析 `Cylinder:prim`（1 形状）。
- **排除项**：YCB 滑脱**并非**由于资产质量错误、惯量异常、碰撞体退化或夹爪 mimic 不对称引起。

---

## 2. 控制变量实验：固定几何、位姿、抓姿与轨迹（36 组真物理试验）

对内置 `can`（`Ø62×108 mm`, `pitch=75°, az=0°, gz=0.559 m, margin=44.0°`）与 YCB `005_tomato_soup_can`（`Ø68×102 mm`, `pitch=75°, az=0°, gz=0.559 m, margin=44.0°`），分别锁定**完全同一条无碰轨迹**，开展三组单因子控制变量试验：

### 2.1 质量梯度（`100–500 g`，默认材质与 `lift_speed=0.35 rad/s`）

| 诊断干预质量 | 内置 `can` (`mu_obj=0.85 → mu_eff=0.675`) 成败 / 各段滑移 (ml/ext/pl/h mm) / 首滑超 10 mm / `dz` | YCB `005_tomato_soup_can` (`mu_obj=0.80 → mu_eff=0.65`) 成败 / 闭合与悬停单指反力 / 各段滑移 / 首滑 / `dz` |
|---:|---|---|
| **100 g** | **PASS** \| `0.05 / 0.04 / 0.04 / 0.04` \| 无 \| `12.22 cm` | **PASS** \| 闭 `5.2/5.8 N`, 悬 `3.03/3.02 N` \| `0.02 / 0.01 / 0.01 / 0.01` \| 无 \| `12.24 cm` |
| **200 g** | **PASS** \| `0.21 / 1.09 / 1.09 / 1.24` \| 无 \| `12.08 cm` | **PASS** \| 闭 `5.1/6.0 N`, 悬 `3.28/3.28 N` \| `0.12 / 0.11 / 0.11 / 0.11` \| 无 \| `12.19 cm` |
| **300 g** | **FAIL** `L6` \| `1.96 / 28.1 / 31.7 / 36.4` \| `extract_wp4@8.78s` \| `8.55 cm` | **临界**（本轮 PASS `8.69 mm`；同参速度组复测 FAIL `micro_lift@6.32s`）\| 悬 `3.64/3.69 N` \| `dz=11.32 / -52.0 cm` |
| **350 g** | **FAIL** `L6` \| `6.23 / 30.2 / 36.2 / 44.0` \| `extract_wp2@7.77s` \| `7.77 cm` | **FAIL** `L6` \| 闭 `4.9/5.8 N`, 脱手 `0.48 N` \| `38.5 / 543.8 / 651.3` \| `micro_lift@6.27s` \| `-51.8 cm` |
| **400 g** | **FAIL** `L6` \| `38.8 / 550.0` \| `micro_lift@6.27s` \| `-49.3 cm` | **FAIL** `L6` \| 闭 `5.0/6.0 N` \| `38.8 / 148.8` \| `micro_lift@6.27s` \| 架内脱手 `-1.8 cm` |
| **500 g** | **FAIL** `L6` \| `38.7 / 149.3` \| `micro_lift@6.27s` \| 架内脱手 `-2.3 cm` | **FAIL** `L6` \| 闭 `4.8/6.1 N` \| `38.6 / 156.5` \| `micro_lift@6.27s` \| 架内脱手 `-1.8 cm` |

### 2.2 摩擦系数控制变量（`350 g` 与 `400 g`，`lift_speed=0.35 rad/s`）

| 物体静/动摩擦 (`mu_eff` 与手指 `0.5` 取平均) | 内置 `can` @ 350 g | YCB `005` @ 350 g | 内置 `can` @ 400 g | YCB `005` @ 400 g |
|---|---|---|---|---|
| `0.50 / 0.45` (`mu_eff = 0.50`) | FAIL `micro_lift@6.27s` (`-52.3 cm`) | FAIL `micro_lift@6.27s` (架内) | FAIL `micro_lift@6.27s` | FAIL `micro_lift@6.27s` |
| `0.80 / 0.75` (`mu_eff = 0.65`) | FAIL `micro_lift@6.27s` (`-50.0 cm`) | FAIL `micro_lift@6.28s` (`-51.8 cm`) | FAIL `micro_lift@6.27s` | FAIL `micro_lift@6.27s` |
| **`1.20 / 1.10` (`mu_eff = 0.85`)** | **PASS** (`slip 18.8mm, dz=10.3 cm`) | **PASS** (`slip 3.11mm, dz=11.85 cm`) | **FAIL** (`slip 32.7mm, dz=8.91 cm`) | **FAIL** `micro_lift@6.27s` (`-51.8 cm`) |

### 2.3 抬升/抽出速度控制变量（`0.15 / 0.35 / 0.60 rad/s`）

| `lift_speed` | 内置 `can` @ 300 g | 内置 `can` @ 350 g | YCB `005` @ 300 g | YCB `005` @ 350 g |
|---:|---|---|---|---|
| `0.15 rad/s` | FAIL (`slip 46.0mm, dz=7.6cm`) | FAIL (`dz=-52.3cm` 慢速持续滑脱) | **PASS** (`slip 9.02mm, dz=11.28cm`) | FAIL `micro_lift@6.57s` (`-51.8cm`) |
| `0.35 rad/s` | FAIL (`slip 36.4mm, dz=8.55cm`) | FAIL (`slip 44.0mm, dz=7.77cm`) | FAIL `micro_lift@6.32s` (`-52.0cm`) | FAIL `micro_lift@6.28s` (`-51.8cm`) |
| `0.60 rad/s` | FAIL (`slip 34.9mm, dz=8.70cm`) | FAIL (`ml滑移飙至22.7mm, dz=6.79cm`) | FAIL `post_lift@13.2s` (`dz=7.84cm`) | FAIL `micro_lift@6.24s` (`-51.8cm`) |

---

## 3. 第一性原理根因结论与后续调整建议（留待单独评审）

1. **实测法向夹持力仅约 `~3.0 N` / 指（非 `10 N` 亦非 `5 N`）**：
   - 利用悬停期实测单指关节反力 `|F_link|` 扣除竖向负载 `F_z = m_finger·g + 0.5·m_obj·g` 后，四个通过工况均给出高度一致的稳态单指法向夹持力：
     - `100 g`：$\sqrt{3.026^2 - 0.965^2} = \mathbf{2.87\text{ N}}$；
     - `200 g`：$\sqrt{3.281^2 - 1.455^2} = \mathbf{2.94\text{ N}}$；
     - `300 g`：$\sqrt{3.642^2 - 1.946^2} = \mathbf{3.08\text{ N}}$；
     - `350 g (mu=1.20)`：$\sqrt{3.707^2 - 2.191^2} = \mathbf{2.99\text{ N}}$。
2. **精确推翻“349 g 为 YCB 专属阈值”假设**：
   - 无论内置光滑圆柱 `can` 还是真实扫描 YCB `005_tomato_soup_can`，在当前冻结夹爪（单指法向力 `~3.0 N` + 手指未绑定防滑材质导致 `mu_eff = 0.65–0.675`）下，静摩擦总上限仅 `2 × 0.65 × 3.0 N ≈ 3.9 N`，叠加微抬/抽出惯性后**真实可靠抓取阈值仅为 `~200–300 g`**（`gripper_parallel_control_cfg.py` 第 27 行亦明文标注该 `10 N` 参数原为“面向现有 100 g 目标”）。
   - 单独调整抬升速度呈非单调效应（过慢导致动滑移累积脱手、过快导致微抬惯性冲击滑移），**无法解决 `≥350 g` 物体的夹持力不足**；提高摩擦至 `1.20` 可将阈值由 `~250 g` 抬至 `~350 g`，但 `400 g` 仍滑脱。
3. **留待单独评审的参数调整建议（本轮不直接改冻结文件）**：
   - 若后续需在真实官方质量的 YCB 日用品（`0.35–1.13 kg`）上开展抓取决策研究，建议经评审后新建版本化夹爪配置（如 `parallel_v2_ycb`），同时：① 为左右夹指碰撞体显式绑定合理防滑橡胶材质（`static=1.0, dynamic=0.9`）；② 将主 Drive `maxForce` 由 `10 N` 提升至 `40–60 N`（使稳态单指法向力达 `~12–20 N`，处于真实 xArm 平行夹爪工程能力范围内，且可稳定持握 1.13 kg 的 `021_bleach_cleanser`）。
