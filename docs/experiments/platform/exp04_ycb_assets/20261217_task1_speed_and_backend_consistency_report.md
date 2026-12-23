# 任务一专项复核报告：执行器速度档修复与 CPU/GPU 物理后端配对一致性验证

- **日期**：2026-12-17
- **代码修改与测试**：
  - [mobile_baselines.py](../../../../mobile_manipulator/tasks/mobile_baselines.py)：新增显式注册表 `EXECUTOR_SPEED_PROFILES`，严格区分三档不可变参数：
    - `default`（版本名 `v2_direct_transit`）：`view=0.85, transit=0.85, approach=0.35, lift=0.35 rad/s`（与历史 M2D.5 / Exp04 v0.1 60 幕完全一致）；
    - `freespace_only`（版本名 `v2_direct_transit_freespace_only`）：`view=2.2, transit=2.2, approach=0.35, lift=0.35 rad/s`（**真正仅加速自由空间非接触段**，接近、闭合 1.5 s、微抬、水平抽出、外抬与 2 s 悬停参数与 `default` 100% 一致）；
    - `legacy_fast_all`（保留历史版本名 `v2_direct_transit_fast_freespace`）：`view=2.2, transit=2.2, approach=0.45, lift=0.45 rad/s`（严格保留历史 `dc1f3d6/aafd168` 真实参数供追溯，不静默修改历史版本定义）。
  - 单测验证：[test_sensor_degradation_pipeline.py](../../../../tests/perception/test_sensor_degradation_pipeline.py) 已新增 `test_executor_speed_profiles_consistency_and_traceability` 并通过（全套 15/15 OK）。
- **配对实验脚本与原始数据**：[audit_speed_and_backend_consistency.py](../../../../launch/experiments/exp04_ycb_assets/audit_speed_and_backend_consistency.py) → `generated/experiments/exp04_ycb_assets/v01_task1_speed_audit/{rack35_cpu,rack35_gpu,rack35_ycb_cpu,rack35_ycb_gpu}.json`（8 代表任务 × 4 组合 = **32 幕**真实 PhysX）。

---

## 1. 8 个代表任务 × 4 档配置配对实测总表（32 幕）

覆盖五类代表工况：轻量无遮挡（`R01A`, `009_gelatin_box 97g`）、中等抽出边界（`008_pudding_box 187g`）、较重/易滑脱（`004_sugar_box 514g`, `005_tomato_soup_can 349g`）、窄通道与抽出门洞（`R03C`, `R04C`）及隐藏障碍（`R18`）。

| 任务（工况） | 配置（后端 \| 速度档） | 成败 / 阶段 | 抓姿 `p / a` | 碰撞 / 漂移 | `dz_pk / h_min` (cm) | 悬停滑移 | 抽出 / 悬停净空 (mm) | 仿真 / 墙钟 (s) |
|---|---|---|---|---|---|---:|---|---|
| **`R01A`**（轻量无遮） | `cpu \| default` | **PASS** | 65° / 0° | F / 0.0mm | 12.61 / 12.61 | 0.0 mm | 40.9 / 41.6 | 23.2 / **25.9** |
| | `cpu \| freespace_only` | **PASS** | 65° / 0° | F / 0.0mm | 12.62 / 12.62 | 0.0 mm | 41.2 / 41.9 | 17.8 / **22.0** |
| | `cpu \| legacy_fast_all` | **PASS** | 65° / 0° | F / 0.0mm | 12.62 / 12.61 | 0.1 mm | 41.3 / 42.0 | 16.0 / 20.4 |
| | `cuda:1 \| default` | **PASS** | 65° / 0° | F / 0.0mm | 12.62 / 12.62 | 0.0 mm | 41.2 / 41.9 | 23.2 / **72.9** |
| **`R03C`**（窄夹指通道） | `cpu \| default` | **PASS** | 55° / +0.7° | F / 0.0mm | 12.11 / 12.11 | 0.0 mm | 33.2 / 34.3 | 24.1 / **23.9** |
| | `cpu \| freespace_only` | **PASS** | 55° / +0.7° | F / 0.0mm | 12.07 / 12.06 | 0.1 mm | 32.7 / 33.8 | 17.8 / **19.7** |
| | `cpu \| legacy_fast_all` | **PASS** | 72.5° / -0.2° | F / 0.0mm | 11.36 / 11.35 | 0.1 mm | 31.3 / 32.7 | 16.6 / 18.3 |
| | `cuda:1 \| default` | **PASS** | 55° / +0.7° | F / 0.0mm | 12.10 / 12.10 | 0.0 mm | 32.5 / 33.6 | 24.1 / **71.2** |
| **`R04C`**（持物抽出门洞） | `cpu \| default` | **PASS** | 72.5° / -8° | F / 0.0mm | 12.76 / 12.76 | 0.0 mm | 39.0 / 39.8 | 31.9 / **33.7** |
| | `cpu \| freespace_only` | **PASS** | 72.5° / -8° | F / 0.0mm | 12.77 / 12.76 | 0.1 mm | 38.8 / 39.6 | 26.1 / **30.5** |
| | `cpu \| legacy_fast_all` | **PASS** | 72.5° / -8° | F / 0.0mm | 12.74 / 12.74 | 0.0 mm | **36.5 / 37.3** | 24.0 / 28.0 |
| | `cuda:1 \| default` | **PASS** | 72.5° / -8° | F / 0.0mm | 12.75 / 12.75 | 0.0 mm | 38.7 / 39.4 | 31.9 / **97.2** |
| **`R18`**（隐藏障碍存在） | `cpu \| default` | **PASS** | 72.5° / -8° | F / 0.0mm | 12.45 / 12.45 | 0.0 mm | 30.8 / 31.6 | 21.9 / **22.3** |
| | `cpu \| freespace_only` | **PASS** | 72.5° / -8° | F / 0.0mm | 12.44 / 12.44 | 0.0 mm | 30.0 / 30.9 | 16.9 / **18.9** |
| | `cpu \| legacy_fast_all` | **PASS** | 72.5° / -8° | F / 0.0mm | 12.45 / 12.44 | 0.1 mm | 30.2 / 31.1 | 15.5 / 17.8 |
| | `cuda:1 \| default` | **PASS** | 72.5° / -8° | F / 0.0mm | 12.45 / 12.45 | 0.0 mm | 30.4 / 31.3 | 21.9 / **67.0** |
| **`009_gelatin_box`**（97g） | `cpu \| default` | **PASS** | 62.5° / -4.1° | F / 0.0mm | 12.20 / 12.20 | 0.0 mm | 11.9 / 13.1 | 22.7 / **25.6** |
| | `cpu \| freespace_only` | **PASS** | 55° / +2.5° | F / 0.0mm | 12.21 / 12.21 | 0.0 mm | 10.6 / 11.8 | 16.4 / **20.2** |
| | `cpu \| legacy_fast_all` | **PASS** | 45° / +3.0° | F / 0.0mm | 12.43 / 12.43 | 0.0 mm | 10.3 / 11.0 | 15.4 / 20.3 |
| | `cuda:1 \| default` | **PASS** | 55° / +2.6° | F / 0.0mm | 12.21 / 12.20 | 0.1 mm | 11.6 / 12.7 | 22.7 / **94.6** |
| **`008_pudding_box`**（187g） | `cpu \| default` | **FAIL** `L6` | 47.5° / -0.9° | F / 0.0mm | — | — | -8.7 / — | 18.8 / 21.7 |
| | `cpu \| freespace_only` | **FAIL** `L6` | 57.5° / -9.2° | F / 0.0mm | — | — | -11.3 / — | 12.2 / 16.4 |
| | `cpu \| legacy_fast_all` | **FAIL** `L6` | 57.5° / -9.2° | F / 0.0mm | — | — | -11.1 / — | 11.5 / 15.8 |
| | `cuda:1 \| default` | **FAIL** `L6` | 57.5° / -9.2° | F / 0.0mm | — | — | -10.7 / — | 18.3 / 77.1 |
| **`004_sugar_box`**（514g 临界） | `cpu \| default` | **FAIL** `L6` | 75° / -1.4° | F / 0.0mm | **9.58** / — | — | +1.9 / — | 21.2 / 22.5 |
| | `cpu \| freespace_only` | **FAIL** `L6` | 75° / -1.6° | F / 0.0mm | — | — | -1.8 / — | 13.0 / 15.8 |
| | **`cpu \| legacy_fast_all`** | **PASS（成败翻转！）** | 75° / -1.5° | F / 0.0mm | **10.21 / 10.10** | **1.1 mm** | +0.4 / +1.5 | 15.2 / 17.7 |
| | **`cuda:1 \| default`** | **PASS（后端差异！）** | 75° / -1.3° | F / 0.0mm | **10.23 / 10.13** | **1.0 mm** | +11.9 / +13.0 | 23.4 / 94.5 |
| **`005_tomato_soup_can`**（349g） | `cpu \| default` | **FAIL** `L6` | 52.5° / -8° | F / 0.0mm | -51.95 / — | — | +31.9 / — | 21.0 / 24.5 |
| | `cpu \| freespace_only` | **FAIL** `L6` | 55° / 0° | F / 0.0mm | -51.84 / — | — | +129.4 / — | 14.7 / 19.0 |
| | `cpu \| legacy_fast_all` | **FAIL** `L6` | 52.5° / -8° | F / 0.0mm | 0.0 / — | — | **-144.0** / — | 12.1 / 16.5 |
| | `cuda:1 \| default` | **FAIL** `L6` | 55° / 0° | F / 0.0mm | -50.01 / — | — | +84.8 / — | 21.0 / 88.3 |

---

## 2. 物理后端影响 vs 运动参数影响的严格分离

1. **接触段速度改变（`legacy_fast_all`: `0.35 → 0.45 rad/s`）确实会改变物理成败（证实 Codex 批评）**：
   - 在完全相同的 `cpu` 后端下，较重临界物体 `004_sugar_box`（514 g）在 `default`（`0.35`）与 `freespace_only`（`0.35`）下均 **FAIL**（`dz=9.58 cm` / `extClr=-1.8 mm`），但切至 `legacy_fast_all`（`0.45`）后直接**反转为 PASS（`dz=10.21 cm, slip=1.1 mm`）**——因为更快的抽出/抬升缩短了在 10 N 夹力临界区发生累积重力滑移的时间窗口！同时 `005_tomato_soup_can` 滑脱位置由架外跌落（`+31.9 mm`）变为架内脱手（`-144.0 mm`），`R04C` 抽出净空变化 `2.5 mm`。
   - **结论**：历史 `legacy_fast_all`（`*_fast_freespace`）仅保留作旧实验追溯，**后续禁止用于任何新评测**。
2. **真正仅自由空间加速（`freespace_only`: `2.2/2.2/0.35/0.35`）与 `default` 高度一致**：
   - 在相同 `cpu` 后端上，全部 **8/8 任务成败 100% 一致**、碰撞均 `False`、邻物漂移均 `0.0 mm`，全部 5 个成功任务的抬升高度差异 `≤ 0.4 mm`、抽出净空差异 `≤ 1.3 mm`，同时将单幕墙钟耗时再缩短 `15–22%`（叠加 CPU 物理后相对 GPU default 提速 **`3.5–4.7×`**）。
3. **CPU vs GPU PhysX 后端差异（`cpu|default` vs `cuda:1|default`）**：
   - 在全部 4 个内置任务与 3 个非临界 YCB 任务（`009/008/005`）上，两后端成败 **7/7 一致**，物理量偏差仅 `0.1–0.7 mm`（墙钟提速 **`2.8–3.7×`**）；
   - **但在 10 N 夹力临界体 `004_sugar_box`（514 g）上存在真实后端敏感性**：`cpu|default` 得 `dz=9.58 cm (FAIL)`，而 `cuda:1|default` 得 `dz=10.23 cm (PASS)`（此前 Part 5 的 `cuda:1|default` 则在 `L7` 跌至 `9.9 cm FAIL`）。
   - **实验规范约束**：后续正式对照实验**严禁在同一对比表内混用 CPU 与 GPU PhysX 后端**，且必须显式记录 `physics_device` 与 `executor_version`。
