# 任务二专项报告：目标类别唯一性修复、单类别随机集（v02）、`025_mug` 类别核查与公平感知对照

- **日期**：2026-12-17
- **遵循边界**：保留历史 `v01` 随机场景清单（`random_shelf_dev_v01_mixed36.json`、`random_shelf_dev_v01_ycb36.json`）及全部历史实验原封不动；暂不开发新实例分割网络；不修改封存 `H1–H4` 与冻结 `Exp04 v0.1`。

---

## 1. 全仓库目标类别唯一性审计与 `multi_instance` 标记

当前课题边界为**“给定目标类别，且场景内该目标类别单实例”**（`OracleSegmenter` 按实例前缀指定目标，`SemanticSegmenter` 按语义类别预测，仅在单目标类别唯一性成立时二者目标定义严格等价）。

独立审计结果（审计清单落盘 `generated/experiments/exp04_random_dev/v02_class_uniqueness_audit.json`）：

| 场景集合 | 总场景数 | 符合单实例唯一 (`single_instance`) | 含同类邻物 (`multi_instance`) | 处理方式 |
|---|---:|---:|---:|---|
| `Exp04 v0.1` 冻结 20 任务 | 20 | **20 / 20** | **0** | 100% 合规，保持冻结 |
| `random_shelf_dev_v01_mixed36.json`（保留） | 36 | 16 / 36 | **20 / 36** | 原文件不动；加载接口自动标注 `target_class_multiplicity='multi_instance'`，禁止直接纳入单目标类别感知对照 |
| `random_shelf_dev_v01_ycb36.json`（保留） | 36 | 26 / 36 | **10 / 36** | 同上 |
| 历史 `YCB_DEG_04_soup_flanked`（保留） | 1 | 0 / 1 | **1 / 1**（`005_tomato_soup_can` + `010_potted_meat_can` 同为 `can`） | 保留旧定义供追溯；新增严格单类别 `degradation_ycb_v2` |
| **新版 `random_shelf_dev_v02_single_class_mixed36.json`** | 36 | **36 / 36** | **0 / 36** | `seed=20261217`，`enforce_unique_target_class=True`，`dataset_split='dev_random_v02_single_class'` |
| **新版 `random_shelf_dev_v02_single_class_ycb36.json`** | 36 | **36 / 36** | **0 / 36** | 同上（71 次尝试→36 场景；`mixed36` 67 次尝试→36 场景） |

**代码与单元测试**：
- [randomized_shelf_scenarios.py](../../../../mobile_manipulator/tasks/randomized_shelf_scenarios.py)：新增 `check_scenario_target_class_uniqueness()`、默认开启 `enforce_unique_target_class=True`，并在 `load_randomized_scenarios_json()` 中对旧版 `v01` 自动补算 `same_class_neighbors` 与 `target_class_multiplicity` 标记；
- [test_randomized_shelf_scenarios.py](../../../../tests/scenes/test_randomized_shelf_scenarios.py)：新增单目标类别唯一性强制校验及 `v01` 标记数（`20/36` 与 `10/36`）回归断言（全部 `15/15` 单测通过）。

---

## 2. `025_mug` 真实 `target_class` 与几何先验映射核查

针对原第五部分报告表 1.1 将 `025_mug` 类别先验误写为 `can` 的问题，直接核查资产注册 [ycb_registry.py](../../../../mobile_manipulator/assets/ycb_registry.py#L242)、日志 `episodes.jsonl` 与 [segmenter.py](../../../../mobile_manipulator/perception/segmenter.py#L44-L56)：

1. **真实 `target_class`**：注册值与实际运行日志均为 **`mug`**（非 `can`）。
2. **在线几何先验映射影响**：`target_class_to_shape_family('mug')` 返回 **`None`**。在 `fit_single_view_geometry()` 中，`shape_family_hint=None` 会同时拟合 `cylinder` 与 `cuboid` 并按残差择优。直接在 `025_mug` 真实扫描点云上定量对比三种先验：
   - **前视单帧点云**（`n=2,351`）：
     - `hint=None` → 自动选 `cylinder`（残差 `0.67 mm < cuboid 1.70 mm`），拟合尺寸 `[80.5, 80.5, 80.5] mm`，`42/42` 候选全部在 `L1` 被拒（`grasp_width_80.5mm_exceeds_80mm`）；
     - `hint='cylinder'` → **与 `hint=None` 完全相同**（`0/42` 通过 `L1`）；
     - `hint='cuboid'` → 尺寸 `[64.5, 80.5, 80.5] mm`，`0/39` 通过 `L1`（局部有效宽度 `81.6–112.8 mm > 80 mm`）。
   - **全表面多视点云**（`n=4,096`）：`hint=None` 与 `hint='cylinder'` 均拟合 `[80.7, 80.7, 80.6] mm`（`0/42` 通过 `L1`），`hint='cuboid'` 为 `[82.3, 89.3, 80.6] mm`（`0/36` 通过 `L1`）。
3. **语义分割词表影响**：`SEMANTIC_CLASS_TO_ID` 仅含 `(background, box, can, bottle, barrier)`，`mug` 不在词表中，因此现有 `SemanticSegmenter` 面对 `target_class='mug'` 会直接返回全空掩膜（未执行推理）。
4. **结论**：`025_mug` 的零可行候选**并非**由于 `mug` 映射为 `None` 选错几何家族导致，而是由两重真实几何原因叠加引起：① 完整杯体直径 `~80.5–80.7 mm` 略超 `80.0 mm` 规划夹宽上限（全杯身包夹在 L1 全被拒）；② 现有中心对称候选器不支持杯沿/环形把手局部抓握。

---

## 3. 修订版单目标类别 YCB 任务：Oracle vs Semantic 公平对照

新增严格通过 `check_scenario_target_class_uniqueness()` 的 `degradation_ycb_v2`（4 任务，将原 `YCB_DEG_04` 中的第二个 `can` `010_potted_meat_can` 替换为 `bottle` 类 `006_mustard_bottle`，并以 `freespace_only` + `cpu` 统一运行 `N0_clean` vs `semantic_liteseg`，原始数据：`generated/experiments/exp04_ycb_assets/v02_degradation_ycb_single_class/`）：

| 任务（均严格单实例类别） | 分割器 | 成败 / 阶段 | 视点 / 移动 | 首帧像素 | `cE / wE` (mm) | 规划命中率 | `v2` 评估 |
|---|---|---|---:|---:|---:|---:|:---:|
| `V2_01_gelatin_clear` (`box`) | `Oracle (N0)` | **PASS** | 1v / 0m | 8,385 | 15.35 / 3.18 | 0.875 | `True` |
| | `LiteSegUNet` | FAIL `no_feasible` | 5v / 1m | **173** | `None` | 0.000 | `None` |
| `V2_02_gelatin_occ` (`box` + `can`) | `Oracle (N0)` | FAIL `no_feasible` | 4v / 2m | 2,359 | 2.35 / 0.98 | 0.000 | `None` |
| | `LiteSegUNet` | FAIL `no_feasible` | 4v / 2m | **0** | `None` | 0.000 | `None` |
| `V2_03_pudding_clear` (`box` 0°) | `Oracle (N0)` | FAIL `L6` 出唇不足 | 1v / 0m | 13,038 | 26.65 / 5.54 | 0.812 | `True` |
| | `LiteSegUNet` | FAIL `no_feasible` | 4v / 2m | **1,261** | 4.76 / 16.47 | 0.000 | `None` |
| **`V2_04_soup_flanked_unique`** (`can` + `box` + `bottle`) | `Oracle (N0)` | FAIL `L6` 滑脱 | 1v / 0m | 21,294 | 0.75 / 0.42 | 0.500 | `True` |
| | **`LiteSegUNet`** | FAIL `L6` 抽出滞留（**成功执行抓取！**） | **1v / 0m** | **10,205** | **2.37 / 0.08** | **0.562** | **`True`** |

> **关键反转与纠偏**：在原含双 `can` 歧义的 `YCB_DEG_04` 中，`LiteSegUNet` 表现出 `cE=83.9 mm, hit=0.0%`，曾被笼统归因于纹理域偏移；**消除同类邻物歧义后，`LiteSegUNet` 在 `V2_04_soup_flanked_unique` 上立即达到 `cE=2.37 mm, wE=0.08 mm, hit=56.2%, v2=True` 并 1 视 0 移触发执行**！这证明原 83.9 mm 误差主要由双 `can` 语义合并导致，而非纯纹理域偏移；但对印刷红白/深褐纸盒（`009_gelatin_box`、`008_pudding_box`），`LiteSegUNet` 仍存在显著的外观域偏移（首帧漏检或仅检出 173–1,261 px）。
