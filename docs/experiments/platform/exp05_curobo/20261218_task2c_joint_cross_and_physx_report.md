# 任务 2C：`{解析 C, VGN} × {自研规划器, cuRobo}` 联合交叉对照与定向真实 PhysX 验收报告

- **日期**：2026-12-18
- **仓库分支 / 基线提交**：`research/active-view-ppo` @ `3bc54a2e8182d27704e3da9fef46da33f487ddf3`
- **依赖的前置报告**：
  - 任务 2A（cuRobo xArm6 适配与同抓姿/绕障/RM4D 对照）：[20261218_task2a_curobo_xarm6_report.md](20261218_task2a_curobo_xarm6_report.md)
  - 任务 2B（VGN 官方预训练模型复现与 10 组回放对照）：[20261218_task2b_vgn_replay_report.md](../exp05_vgn/20261218_task2b_vgn_replay_report.md)
- **执行与隔离口径**：
  - 离线规划（`env_curobo`, RTX 2060 CUDA）与真实物理验证（`env_isaaclab`, `--headless --device cpu --render-gpu 0 --rendering_mode performance`）严格分进程串行、单 Isaac Sim 实例运行；
  - 全部真实物理执行均锁死默认接触速度 **`0.35 rad/s`**、冻结平行夹爪、冻结 `XARM6_COMFORT_LIMITS_DEG` 舒适限位、120 Hz 分阶段接触审计 `PhaseContactAuditor` 与严格 3D 精确网格包络抽出 + `≥10 cm` 抬升 + `2.0 s` 悬停判据；
  - 仅对**通过独立 15 轴 OBB 碰撞审计**的 10 条代表性轨迹执行 PhysX（9 条在线算法轨迹 + 1 条严格单列的 `C06` 离线手选杯沿探针 cuRobo 轨迹）。
- **核心脚本与原始数据**：
  - 2×2 交叉汇总与轨迹打包：[build_task2c_joint_cross_eval.py](../../../../launch/experiments/exp05_curobo/build_task2c_joint_cross_eval.py)
  - 定向单实例 PhysX 验证：[verify_task2c_physx_isaac.py](../../../../launch/experiments/exp05_curobo/verify_task2c_physx_isaac.py)
  - 离线矩阵与轨迹包：[task2c_offline_cross_matrix.json](../../../../generated/experiments/exp05_joint/task2c_offline_cross_matrix.json)、`generated/experiments/exp05_joint/task2c_physx_bundle.json`
  - 真实 PhysX 120 Hz 逐幕结果：[task2c_physx_table_results.json](../../../../generated/experiments/exp05_joint/task2c_physx_table_results.json)、[task2c_physx_shelf_results.json](../../../../generated/experiments/exp05_joint/task2c_physx_shelf_results.json)

---

## 一、核心归因结论（各模块解决了什么、哪些能力仍缺失）

1. **cuRobo 真实解决了什么（经 120 Hz PhysX 闭环实证 `4/4` 零意外接触通关）**：
   - **普通货架正例与精准跟踪（`S1`）**：`C02` 解析 C 首选 `off_0087` 经 cuRobo 五阶段规划在真实 PhysX 中以 **`extM = +19.72 mm, holdM = +19.44 mm, dz = 12.34 cm, slip = 0.01 mm, 0 意外接触`** 一次通关；
   - **消除第一批遗留的 `C04` 掌部轻触隐患（`S4`）**：第一批中自研规划器将 `C04` 长盒的安全 `+5.0 mm` 偏心解 `off_0035` 误判为 `L2_ik` 无解，导致执行次毫米掌隙的 `off_0043`（触发 `3,144` 步 `xarm_link6` 意外碰目标）；本轮 cuRobo 挽救 `off_0035` 并在真实 PhysX 中以 **`approach_drift = 0.0 mm, extM = +33.41 mm, holdM = +33.02 mm, dz = 12.33 cm, 0 步掌部接触, 0 意外接触（9,126 步正常夹持）`** 完美通关；
   - **3D 避障绕行能力落地真实 PhysX（`S3`）**：在 `C02 + D01` 悬空障碍（自研撞穿 `-36.92 mm` 失败）中，cuRobo（`sphere_buffer=8 mm`）不仅离线通过 15 轴 OBB 审计（`+8.29 mm`），在真实 PhysX 关节跟踪后实际走出的轨迹对虚拟绕障障碍仍保持 **`+6.53 mm` 精确 OBB 正净空**，并完整取出目标（`extM = +19.71 mm, dz = 12.34 cm, 0 意外接触`）；
   - **兼容非图元局部抓法与纯点云 AABB 持物退出（`S8` 离线探针）**：`C06` 货架马克杯前杯沿手选抓姿经 cuRobo 规划在真实 PhysX 中以 **`extM = +14.81 mm, holdM = +14.54 mm, dz = 13.85 cm, slip = 0.00 mm, 0 意外接触`** 完整取出（`tilt = 26.61°`）。
2. **官方 VGN 预训练模型解决了什么、又暴露了哪两道未解缺口**：
   - **已解决的问题**：不依赖图元拟合（`est_geometry=None`），在纯在线目标点云关联下对含邻物场景（`C09/C10`）保持零误抓（`0` 邻物扰动），且经纯在线前向工作空间锥 Pre-NMS 适配后，能在解析 A/C 均因平面接近受阻而 `0/18` 无解的 `C10` 通道阻塞场景中提出斜向绕过邻物的候选（`vgnfc_0002`, `fN = +22.13 mm`，真实 PhysX 中邻物漂移 **`0.0 mm`**、0 邻物接触）；
   - **缺口 1（低平前视 TSDF 偏浅 → 全部 6 组 VGN 候选真实 PhysX `0/6` 取出失败）**：尽管 6 组代表性 VGN 候选（`T1/T2` 桌面 `C01`、`S2` 货架 `C02`、`S5` 货架 `C04`、`S6/S7` 货架 `C10`）全部通过在线规划、15 轴 OBB 碰撞审计与事后 `offline_v2=True`，但因低平前视腕部相机掠射顶面导致 TSDF 窄带呈前厚（`30 mm`）顶薄（`~9 mm`）畸变，顶视训练的 VGN 将抓心偏浅地落在前上棱角外侧——**指尖仅探入盒体前表面 `0.9–6.3 mm`**！真实 PhysX 中：`T1 / S6 / S7` 闭合推开/夹空（`gap = 3.84–5.81 mm`），`T2 / S2` 捏前上棱角致盒前倾 `90°` 倒地，`S5` 虽叼出货架（`extM = +70.03 mm`）却因吃深仅 `4.0 mm` 在架外力矩失衡滑脱掉地（`dz = -52.64 cm`）。
   - **缺口 2（异形 `025_mug` 局部抓法仍空缺）**：在线解析 C（受圆柱直径 `80.6 mm > 80 mm` 限制）与预训练 VGN（受 `7.5 mm` 粗体素宽预测 `39.8–60.0 mm` 与冻结厚指 `32×31.9 mm` 冲突限制）在 `C05–C08` 均为 **`0/4`**，而 `S8` 离线探针证实只要上游能给出精准局部杯沿抓姿，cuRobo 与冻结夹爪即可零意外接触完整取出。
3. **本平台离线评估器的隐藏盲区被 2C 实证暴露**：
   - `T1/T2/S2/S5/S6/S7` 全部获得 **`offline_v2 = True`** 却在真实 PhysX 上 `0/6` 夹空/滑脱，证明当前 `compound_geom_eval.py (v2)` 与在线 Stage 2 检查**只验证了“不碰撞”，未验证“两指夹持有效咬合深度 / 质心支撑力矩”**。这一缺口应在进入下一阶段外部抓取模型评估前优先补齐。

---

## 二、离线 2×2 交叉对照总表（10 组 `obs_replay_v1` + D01 绕障）

统一口径：固定底盘 `(0.28, 0, 0)`、起始态 `q_home`（`D01` 为 `SV_left`）、`K=16`、严格独立 15 轴 OBB 审计。

| 代表工况 | 解析 `C` × 自研 | 解析 `C` × cuRobo | `VGN` 原仓 × 自研/cuRobo | `VGN-FC` 前向锥 × 自研 | `VGN-FC` 前向锥 × cuRobo | 关键归因 |
|---|---|---|---|---|---|---|
| `C01` 桌面轻盒 (2v) | **8 解** (`v2=8`) | **PASS**（+挽救 `off_0075`） | **1 解** (`v2=1`) / **1 解** | **1 解** (`v2=1`) | **1 解** (`v2=1`) | VGN 规划通过但指尖仅入盒 `0.9 mm`，PhysX 失败 |
| `C02` 货架轻盒 (1v/2v) | **11 / 8 解** | **PASS**（+挽救 `off_0075`） | 0 / 0 | **1 (1v) / 0 (2v)** | **1 (1v) / 0 (2v)** | 解析 `C + cuRobo` PhysX 一次通关；VGN 偏浅前倾 |
| **`C02 + D01` 悬空绕障** | **FAIL**（撞穿 `-36.9 mm`） | **PASS**（8mm buf `+8.29 mm`） | — | — | — | **cuRobo 独有 3D 绕障收益**，PhysX 实测 `+6.53 mm` 通关 |
| `C04` 货架长盒 (2v) | **9 解**（但 `off_0035` 判 `L2_ik` 无解，首推窄掌隙 `off_0043`） | **PASS + 挽救 `off_0035`**（`+5.0 mm` 掌隙） | 0 / 0 | **1 解** (`v2=1`) | **1 解** (`v2=1`) | **cuRobo 彻底根治第一批 `3,144` 步掌部接触**；VGN 吃深仅 `4 mm` 架外滑脱 |
| `C09` 货架视线邻物 (2v) | **7 解** (`v2=7`) | **PASS** | 0 / 0 | **1 解** (`v2=1`) | **1 解** (`v2=1`) | 目标关联精准排除前挡罐头 22 个候选 |
| `C10` 货架通道邻物 (2v) | **0 解**（安全拒止） | **0 解**（安全拒止） | 0 / 0 | **1 解** (`v2=1, fN=+22.1mm`) | **1 解** (`v2=1, fN=+22.1mm`) | VGN 提出斜向绕邻物抓姿且 PhysX 0 碰邻物，但吃深 `3.2 mm` 滑空 |
| `C05–C08` 异形马克杯 (×4) | **0 / 4** | **0 / 4**（无在线候选） | **0 / 4** | **0 / 4** | **0 / 4** | 在线端两类生成器均缺失冻结厚指可用的局部杯沿抓法 |
| *【仅离线探针】`C06` 杯沿* | *PASS（第一批 PhysX 通关）* | ***PASS（本次 PhysX 通关）*** | — | — | — | *证明后端与夹爪均具备能力，纯属前端局部抓姿生成瓶颈* |

---

## 三、定向真实 PhysX 120 Hz 验收逐幕证据表（共 10 幕：9 在线 + 1 离线探针）

全链路对照：**抓姿来源 → 精确规划 & 独立 OBB 审计 → 真实 120 Hz PhysX 执行与完整取出**（所有轨迹默认接触速度 `0.35 rad/s`，CPU PhysX，单实例顺序执行）。

| 试验 ID | 分类 / 场景 | 抓姿来源 → 规划器 | 离线 `v2` / 指尖探入盒深 | PhysX 结局 | 闭合指距 / 抬升 `dz` | 抽出末 / 保持末网格净空 | 最大倾角 / 滑移 | 邻物漂移 / 绕障实测净空 | 120 Hz 非预期接触审计 |
|---|---|---|---|---|---:|---:|---:|---:|---|
| `T1` | 在线 · `C01` 桌面轻盒 | 原仓 VGN (`vgn_0000`) → 自研 | `True` / `0.9 mm` | **FAIL** `L6_lift` | `3.84 mm` / `0.0 cm` | `-208.1 / -208.1 mm` | `0.01°` / `272 mm` | `0.0 mm` / — | 夹空在桌（`floor_drag 1,224`；0 碰臂/掌） |
| `T2` | 在线 · `C01` 桌面轻盒 | 原仓 VGN (`vgn_0000`) → cuRobo | `True` / `0.9 mm` | **FAIL** `L6_lift` | `58.09 mm` / `-0.95 cm` | `-233.6 / -233.6 mm` | `90.0°` / `300 mm` | `0.0 mm` / — | 蹭前上棱前倾倒地（`floor_drag 1,500`） |
| **`S1`** | 在线 · `C02` 货架轻盒 | 解析 `C` (`off_0087`) → **cuRobo** | `True` / `44.2 mm` | **PASS ✓** | `56.00 mm` / **`12.34 cm`** | **`+19.72 / +19.44 mm`** | `0.21°` / `0.01 mm` | `0.0 mm` / — | **`0` 意外接触**（`5,562` 正常夹持） |
| `S2` | 在线 · `C02` 货架轻盒 | `VGN-FC` (`vgnfc_0000`) → cuRobo | `True` / `6.3 mm` | **FAIL** `L6_lift` | `62.28 mm` / `-0.95 cm` | `-216.1 / -216.1 mm` | `90.0°` / `275 mm` | `0.0 mm` / — | 捏前上棱前倾倒地（`floor_drag 1,307`） |
| **`S3`** | 在线 · `C02 + D01` 绕障 | 解析 `C` (`off_0087`) → **cuRobo (8mm)** | `True` / `44.2 mm` | **PASS ✓** | `56.00 mm` / **`12.34 cm`** | **`+19.71 / +19.42 mm`** | `0.19°` / `0.04 mm` | `0.0 mm` / **`+6.53 mm`** | **`0` 意外接触**（`5,562` 正常夹持） |
| **`S4`** | 在线 · `C04` 货架长盒 | 解析 `C` 偏心 (`off_0035`) → **cuRobo 挽救** | `True` / `50.2 mm` | **PASS ✓** | `36.53 mm` / **`12.33 cm`** | **`+33.41 / +33.02 mm`** | `1.41°` / `0.51 mm` | `0.0 mm` / — | **`0` 意外接触（0 掌触 vs 第一批 3,144 步）** |
| `S5` | 在线 · `C04` 货架长盒 | `VGN-FC` (`vgnfc_0002`) → cuRobo | `True` / `4.0 mm` | **FAIL** `L6_lift` | `33.91 mm` / `-52.64 cm` | `+70.03 / +70.03 mm` | `88.6°` / `657 mm` | `0.0 mm` / — | 叼前缘出架后滑脱掉地（`drag 1,030 / ground 818`） |
| `S6` | 在线 · `C10` 通道阻挡 | `VGN-FC` (`vgnfc_0002`) → 自研 | `True` / `3.2 mm` | **FAIL** `L6_lift` | `4.50 mm` / `0.0 cm` | `-215.3 / -215.3 mm` | `3.62°` / `324 mm` | **`0.0 mm`** / — | **0 碰邻物**，但偏浅推开 `12.0 mm` 夹空 |
| `S7` | 在线 · `C10` 通道阻挡 | `VGN-FC` (`vgnfc_0002`) → cuRobo | `True` / `3.2 mm` | **FAIL** `L6_lift` | `5.81 mm` / `0.0 cm` | `-215.9 / -215.9 mm` | `3.06°` / `325 mm` | **`0.0 mm`** / — | **0 碰邻物**，但偏浅推开 `11.8 mm` 夹空 |
| **`S8`** | *【离线探针】`C06` 货架杯* | *手选前杯沿 → **cuRobo*** | *`True` / 入腔* | **PASS ✓** | *`12.04 mm` / **`13.85 cm`*** | ***`+14.81 / +14.54 mm`*** | *`26.61°` / `0.00 mm`* | *`0.0 mm` / —* | ***`0` 意外接触***（接近期指尖微蹭杯壁 108 步、位移 `1.14 mm`） |

> **底盘驻车实测**：全部 10 幕 120 Hz 驻车平移峰值 `0.92–1.79 mm`（与 M2D.5 基线一致）；总墙钟耗时：桌面组 2 幕 `111.0 s`，货架组 8 幕约 `508 s`（前 2 幕 `128.6 s` + 断点续跑后 6 幕 `379.5 s`）。

---

## 四、可复现命令与下一项最小判别实验建议

### 4.1 可复现命令

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator

# 1) 汇总离线 2×2 交叉矩阵并生成 10 条独立审计轨迹包（env_curobo）
PYTHONPATH="$PWD/third_party/curobo:$PWD" \
  "$HOME/miniconda3/envs/env_curobo/bin/python" -Bu \
  launch/experiments/exp05_curobo/build_task2c_joint_cross_eval.py

# 2) 单实例顺序执行桌面组（2 幕）真实 PhysX 验收（env_isaaclab）
"$HOME/miniconda3/envs/env_isaaclab/bin/python" -Bu \
  launch/experiments/exp05_curobo/verify_task2c_physx_isaac.py \
  --headless --device cpu --render-gpu 0 --rendering_mode performance \
  --scene-group table \
  --bundle-json generated/experiments/exp05_joint/task2c_physx_bundle.json \
  --out-json generated/experiments/exp05_joint/task2c_physx_table_results.json

# 3) 待桌面组完全退出后，单实例执行货架组（8 幕）真实 PhysX 验收（env_isaaclab）
"$HOME/miniconda3/envs/env_isaaclab/bin/python" -Bu \
  launch/experiments/exp05_curobo/verify_task2c_physx_isaac.py \
  --headless --device cpu --render-gpu 0 --rendering_mode performance \
  --scene-group shelf \
  --bundle-json generated/experiments/exp05_joint/task2c_physx_bundle.json \
  --out-json generated/experiments/exp05_joint/task2c_physx_shelf_results.json
```

### 4.2 下一项最小判别实验建议（待共同评审确认后再执行）
1. **补齐有效夹持咬合深度检查（在线 Stage 2 + 离线 `v2`）**：要求两指内腔在接近方向上沿指尖回退区域存在最小有效目标点云纵深/双侧接触支撑（例如沿指长咬合深度 `≥ 15 mm`），并在 `T1/T2/S2/S5/S6/S7` 与 `S1/S3/S4/S8` 上验证能否 `100%` 区分“偏浅夹空”与“稳态夹持”；
2. **混合规划器路由验证（`RM4D 仅排序 + 自研快筛 + cuRobo 按需接管`）**：在 `obs_replay_v1` 全集验证：常规候选由自研规划器（`~0.38 s`）快速筛选，仅当出现窄掌隙需改选偏心解（如 `C03/C04 off_0035`）、直连过渡碰撞（`D01`）或自研 `L2_ik` 全败时按需唤醒 cuRobo（`~5.0 s`, `sphere_buffer=8 mm`），兼顾成功率、安全性与规划延迟；
3. **非规则/局部抓姿生成器选型（针对 `025_mug` 与低平前视分布）**：VGN 预训练受限于 `40³` 粗体素 + Panda 顶视分布，下一步若要真正解决 `025_mug` 局部杯沿与低平货架深咬合，建议在**同一 `obs_replay_v1` 回放集**上做一项最小判别实验：对比“点云直接预测局部表面接触对的 6-DoF 模型（如 Contact-GraspNet / GraspNet-Baseline）”或“对本平台冻结宽指几何显式建模的局部杯沿/边缘候选生成”。

---

## 补充勘误（2026-12-21 第二批阶段性评审，保留原始实验记录不变）

1. **`D01` 绕障净空界定**：`S3` 中 `+6.53 mm` 净空是对实际执行路点与**虚拟障碍物**进行 OBB 复核的结果，不代表实体刚体障碍物下的逐物理步绕障已完全通过。
2. **VGN 6 次物理失败的多因解释**：`T1/T2/S2/S5/S6/S7` 失败同时涉及低平前视 TSDF 畸变、`7.5 mm` 体素分辨率、TCP 转换、指长、闭合接触平衡及较大水平偏心距等多项因素，不预设唯一根因；`offline_v2` 当时缺少有效夹持深度、双侧支撑与稳定性评价，亦暂不设立统一 `15 mm` 硬阈值（详细分层诊断见任务 3D.2）。
3. **离线存在性对照独立性**：`S8` 手选马克杯杯沿探针仅作为冻结夹爪物理存在性离线对照，严格独立于一切在线算法结果。
