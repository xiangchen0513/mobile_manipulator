# 任务七摸底报告：新版单目标类别随机开发集（v02_single_class_mixed36）完整 36 幕 B5 基线分层统计

- **日期**：2026-12-17
- **代码基线**：`research/active-view-ppo`（任务四基线 `b792d6d` 之上）
- **场景清单**：[random_shelf_dev_v02_single_class_mixed36.json](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/tasks/random_shelf_dev_v02_single_class_mixed36.json)（`36/36` 严格满足单目标类别唯一性 `target_class_multiplicity == 1`，不按策略成败筛除任何困难场景）
- **实验入口与参数**：`run_ycb_single_and_degraded_exp.py --mode random_dev_sample --conditions N0_clean --policies B5_Joint_Greedy --speed-profile freespace_only --device cpu --render-gpu 1`
  - **后端与速度档位**：CPU PhysX + GPU 1（RTX 3070 Ti）渲染，`freespace_only`（自由空间 `2.2 rad/s`，接近/微抬/抽出/外抬严格保持默认 `0.35 rad/s`，任务一已验证与 `cpu|default` 物理一致）
- **原始数据**：[episodes.jsonl](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp04_random_dev/v02_single_class_mixed36_b5_full36/episodes.jsonl)、[summary.json](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp04_random_dev/v02_single_class_mixed36_b5_full36/summary.json)

---

## 1. 总体表现（全部 36 幕，无删减）

| 指标 | 数值 | 说明 |
|---|---:|---|
| 总幕数 | `36` | 内置规则物体 `15` 幕 + YCB 真实扫描物体 `21` 幕，单目标类别 100% 唯一 |
| 完整出架并悬停 2 s 成功数（`PASS`） | **`5 / 36` (`13.9%`)** | 内置 `4/15 (26.7%)` vs YCB `1/21 (4.8%)` |
| 实际执行物理抓取数（`executed_grasp`） | **`8 / 36` (`22.2%`)** | 执行后物理成功率 `5/8 (62.5%)`；`<=200 g` 物体执行后 `5/6 (83.3%)` |
| 物理碰撞次数 | **`0 / 36`** | 全集零碰撞；最大邻物漂移 `4.8 mm` |
| 首帧目标检出率（`init_detect_rate`） | `34 / 36` (`94.4%`) | 平均有效深度比 `0.9444` |
| 平均中心误差 / 宽度误差 | `7.49 mm` / `10.46 mm` | 宽度误差主要被非圆柱 YCB 强套圆柱先验拉高（见第 2 节） |
| 平均观察次数 / 规划命中率 | `3.47` 次 / `5.86%` | `28/36` 未找到可行规划解（其中 `13` 幕为上游 `0` 候选进入规划，`15` 幕为下游规划全拒绝） |
| 平均仿真时间 / 规划计算 / 墙钟时间 | `16.91 s` / `3.81 s` / `31.21 s` | 全集 36 幕总耗时 `19m 04s` |

---

## 2. 多维度分层统计

### 2.1 按资产来源与语义类别分层

| 维度 | 分组 | 幕数 `n` | `PASS` 成功率 | 执行抓取 | 上游 `plans == 0` | 失败阶段分布 |
|---|---|---:|---:|---:|---:|---|
| **资产来源** | Built-in（内置规则物体） | `15` | **`4/15` (`26.7%`)** | `5/15` | **`0`** | `PASS: 4`, `L6: 1`, `no_feasible_grasp: 10` |
| **资产来源** | YCB（真实扫描物体） | `21` | **`1/21` (`4.8%`)** | `3/21` | **`13`** | `PASS: 1`, `L6: 2`, `no_feasible_grasp: 18` |
| **语义类别** | `bottle` | `10` | `2/10` (`20.0%`) | `4/10` | `4` | `PASS: 2`, `L6: 2`, `no_feasible_grasp: 6` |
| **语义类别** | `box` | `13` | `2/13` (`15.4%`) | `2/13` | `5` | `PASS: 2`, `no_feasible_grasp: 11` |
| **语义类别** | `can` | `9` | `1/9` (`11.1%`) | `2/9` | `0` | `PASS: 1`, `L6: 1`, `no_feasible_grasp: 7` |
| **语义类别** | `mug` | `4` | `0/4` (`0.0%`) | `0/4` | **`4`** | `no_feasible_grasp: 4`（100% 超 `80 mm` L1 上限） |

### 2.2 按物体质量分层（独立印证任务三 `~200–300 g` 夹爪载荷上限）

| 质量区间 | 幕数 `n` | `PASS` 成功率 | 执行抓取 | 执行后物理成功率 | 上游 `plans == 0` | 失败阶段分布 |
|---|---:|---:|---:|---:|---:|---|
| **`<= 200 g`** | `23` | **`5/23` (`21.7%`)** | `6/23` | **`5/6` (`83.3%`)** | `7` | `PASS: 5`, `L6: 1 (#14 bottle 8.0cm)`, `no_feasible: 17` |
| **`200 – 350 g`** | `1` | `0/1` (`0.0%`) | `0/1` | — | `0` | `no_feasible: 1 (#30 soup_can 349g)` |
| **`> 350 g`** | `12` | **`0/12` (`0.0%`)** | `2/12` | **`0/2` (`0.0%`)** | `6` | `L6: 2 (#16 meat_can 370g, #17 mustard 603g)`, `no_feasible: 10` |

### 2.3 按夹持宽度（`min_xy`）与长轴尺寸（`max_xy`）分层（独立印证任务四/六掌筛截断）

| 几何维度 | 分组 | 幕数 `n` | `PASS` 成功率 | 执行抓取 | 上游 `plans == 0` | 根因说明 |
|---|---|---:|---:|---:|---:|---|
| **最小宽 `min_xy`** | `<= 65 mm` | `24` | **`5/24` (`20.8%`)** | `8/24` | `6` | 唯一产生执行与成功抓法的区间 |
| **最小宽 `min_xy`** | `65 – 80 mm` | `8` | `0/8` (`0.0%`) | `0/8` | `3` | `can_wide`/`soup_can`/`cracker_box`/`bleach`，预开口裕量极窄 |
| **最小宽 `min_xy`** | `> 80 mm` | `4` | `0/4` (`0.0%`) | `0/4` | **`4`** | 全部为 `ycb_025_mug`（`93×105 mm`），`L1` 100% 拒绝 |
| **长轴 `max_xy`** | `compact <= 102 mm` | `25` | **`5/25` (`20.0%`)** | `8/25` | `4` | 半深未触发居中采样 `50.85 mm` 掌部硬筛 |
| **长轴 `max_xy`** | **`long > 102 mm`** | `11` | **`0/11` (`0.0%`)** | **`0/11`** | **`9/11` (`81.8%`)** | `003_cracker_box`/`008_pudding_box`/`021_bleach`/`025_mug`，居中采样触发 `palm_gap < 1 mm` 截断 |

### 2.4 按场景家族、纵深与横向偏置分层

| 维度 | 分组 | 幕数 `n` | `PASS` 成功率 | 执行抓取 | 上游 `plans == 0` | 失败阶段分布 |
|---|---|---:|---:|---:|---:|---|
| **布局家族** | `rand_sparse_open` | `7` | `1/7` (`14.3%`) | `4/7` | `2` | `PASS: 1`, `L6: 3`, `no_feasible: 3` |
| **布局家族** | `rand_mid_open` | `2` | `1/2` (`50.0%`) | `1/2` | `1` | `PASS: 1`, `no_feasible: 1` |
| **布局家族** | `rand_sparse_occ` | `4` | `1/4` (`25.0%`) | `1/4` | `3` | `PASS: 1`, `no_feasible: 3` |
| **布局家族** | `rand_dense_occ` | `9` | `2/9` (`22.2%`) | `2/9` | `2` | `PASS: 2`, `no_feasible: 7` |
| **布局家族** | `rand_mid_occ` | `11` | `0/11` (`0.0%`) | `0/11` | `3` | `no_feasible: 11` |
| **布局家族** | `rand_dense_open` / `sparse_gate` / `dense_gate` | `3` | `0/3` (`0.0%`) | `0/3` | `2` | `no_feasible: 3` |
| **纵深 `d`** | `<= 18 cm` / `18–24 cm` / `> 24 cm` | `14 / 12 / 10` | `14.3% / 16.7% / 10.0%` | `4 / 2 / 2` | `7 / 2 / 4` | 深处 `>24 cm` 仍有 `#21 can (d=25.2cm)` 成功 |
| **横向 `|y|`** | `<= 15 cm` / `15–25 cm` / `> 25 cm` | `27 / 6 / 3` | `7.4% / 33.3% / 33.3%` | `5 / 2 / 1` | `10 / 2 / 1` | 中心区聚集了更多遮挡与宽/长 YCB 目标 |

### 2.5 按失败阶段与具体物体实例分层

| 失败阶段（细分上游/下游） | 幕数 | 占比 | 代表实例与主导机制 |
|---|---:|---:|---|
| **`PASS`** | **`5`** | `13.9%` | `#18 bottle`, `#21 can`, `#23 ycb_009_gelatin_box`, `#28 box`, `#29 bottle_slim`（全部 `<=160 g`、`min_xy<=62 mm`、`max_xy<=89 mm`） |
| **`L6_lift_achieved` (已执行抓后失败)** | **`3`** | `8.3%` | `#14 bottle`（出架 `+57.5mm` 但举升 `8.0<10.0cm`）、`#16 ycb_010_potted_meat_can`（`370g`, `v2=False`, 强套圆柱先验致宽向撞指+失稳）、`#17 ycb_006_mustard_bottle`（`603g`, `v2=False`, 扁瓶强套圆柱致 `wE=46.3mm`+超载荷） |
| **`no_feasible_grasp (plans == 0)`** | **`13`** | **`36.1%`** | **全部 13 幕均为 YCB**（`025_mug ×4`, `006_mustard ×3`, `003_cracker_box ×2`, `008_pudding_box ×2`, `021_bleach ×1`, `009_gelatin_box ×1`）：由类别形状先验失配（扁瓶/方罐强套 `cylinder`）、`>80mm` 宽度硬拒及 `>102mm` 居中掌筛拦截共同导致 |
| **`no_feasible_grasp (plans > 0)`** | **`15`** | **`41.7%`** | 内置 `10` 幕 + YCB `5` 幕（`pl = 25–96`）：遮挡走廊阻塞、有限候选预算与 `B5` 底盘后退/偏离失误叠加 |

---

## 3. 新版几何评估器 `geom_eval_v2` 在 8 次实际物理执行上的表现复核

| 场景 | 目标物体 | 物理结果 | 原因 | `geom_eval_v2` | 旧版 `offline_gt_ok` | `v2` 关键诊断字段 |
|---|---|---|---|---|---|---|
| `#18` | `bottle` | **PASS** | `extClr=+42.5mm` | **`True`** | `False` *(误拒)* | `sym=49.2mm, preopen=+32.7mm, neigh=+36.8mm` |
| `#21` | `can` | **PASS** | `extClr=+39.8mm` | **`True`** | `True` | `sym=62.6mm, preopen=+21.5mm, neigh=+121.2mm` |
| `#23` | `ycb_009_gelatin_box` | **PASS** | `extClr=+14.7mm` | **`True`** | `True` | `sym=49.2mm, preopen=+28.3mm, neigh=+71.9mm` |
| `#28` | `box` | **PASS** | `extClr=+33.3mm` | **`True`** | `True` | `sym=77.9mm, preopen=+10.1mm, neigh=+45.1mm` |
| `#29` | `bottle_slim` | **PASS** | `extClr=+41.1mm` | **`True`** | `False` *(误拒)* | `sym=54.4mm, preopen=+21.9mm, neigh=+9.8mm` |
| `#14` | `bottle` | **FAIL (`L6`)** | `extClr=+57.5mm, dz=8.0cm` | `True` | `True` | 几何完全可行，纯物理举升高度差 `2 cm` |
| `#16` | `ycb_010_potted_meat_can` | **FAIL (`L6`)** | `extClr=-342.8mm` | **`False`** *(精准预警)* | `False` | `sym=133.4mm, preopen=-47.8mm, finger_hits_target(-14.8mm)` |
| `#17` | `ycb_006_mustard_bottle` | **FAIL (`L6`)** | `extClr=-199.9mm` | **`False`** *(精准预警)* | `False` | `sym=86.4mm, preopen=-11.3mm, finger_hits_target(-4.0mm)` |

- 在随机开发集 8 次真实物理执行上，**`geom_eval_v2` 与物理结果的吻合率达到 `7/8 (87.5%)`**（全部 5 次成功 `5/5` 判 `True`，2 次因形状先验错配导致撞指跌落的失败 `2/2` 精准预警 `False`），显著优于旧版规则代理 `offline_gt_ok`（`5/8 = 62.5%`，在两个带瓶肩规则水瓶上仍误报 `False`）。

---

## 4. 关键研究启示与结论边界

1. **彻底打破“B5 已接近天花板”的旧印象**：在固定规则布局 `Exp04 v0.1` 中 `B5` 取得 `18/18` 成功，但在未加筛选、融合 YCB 真实物体与随机姿态/遮挡的 `v02_single_class_mixed36` 上，`B5` 整体成功率骤降至 **`13.9% (5/36)`**（内置物体 `26.7%`，YCB `4.8%`），暴露出真实、非人为构造的巨大能力缺口。
2. **明确区分“工程前置瓶颈”与“后续决策研究问题”**：
   - 在直接对比高级学习决策（PPO / VOI / 风险校准）之前，随机集上超过一半的失败（`13/36` `plans == 0` + 重物滑脱 + 扁瓶/方罐强套圆柱先验）来自**三项纯基础前置瓶颈**：（a）形状家族先验硬绑定类别导致 `006_mustard_bottle`/`010_potted_meat_can` 拟合失真；（b）仅几何中心采样导致 `max_xy > 102 mm` 长盒被 `palm_gap` 100% 拦截；（c）冻结夹爪 `maxForce = 10 N` + 默认 `mu = 0.5` 指面摩擦导致 `> 300 g` 载荷可靠抓取受限。
   - 与此同时，即便在排除上述三项的内置轻物（`15` 幕，`0` 幕 `plans == 0`）上，随机遮挡与 `B5` 贪婪底盘移动仍造成了 `10/15` 的规划失败，说明**受限杂乱货架下的视角-底盘-抓姿协同搜索**确实存在真实、扎实的研究空间。
3. **本清单定位**：`v02_single_class_mixed36` 作为通用开发诊断集完整保留全部 36 个场景（包括困难与硬件受限场景），不按策略表现筛选；封存测试集 `H1–H4` 与 `Exp04 v0.1` 20 任务全程保持原状未动。
