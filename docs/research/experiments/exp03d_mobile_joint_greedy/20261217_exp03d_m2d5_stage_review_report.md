# M2D.5 阶段性修复、公平对照、规划前可行性排序小试与评审报告

> 生成时间：2026-12-17  
> 分支：`research/active-view-ppo`（基于 M2C 提交 `e8eaabd`，本轮待阶段评审后再提交，暂未启动大规模 PPO 训练）  
> 关联独立复核：[20261216_m2d_independent_review.md](file:///home/xiangchen/isaac/projects/mobile_manipulator/docs/research/experiments/exp03d_mobile_joint_greedy/20261216_m2d_independent_review.md)、[20261216_mecanum_base_modeling_analysis.md](file:///home/xiangchen/isaac/projects/mobile_manipulator/docs/research/experiments/exp03d_mobile_joint_greedy/20261216_mecanum_base_modeling_analysis.md)  
> 历史数据保留说明：原 M2D-1/2/3 全部原始数据目录（`165927 / 170843 / 172010 / 173904 / 182111`）完整保留未改动；本报告全部正式对照均采用修复后的**同一版本代码**独立运行获得。

---

## 1. 修复清单、底盘建模收口与单元测试验证

### 1.1 底盘建模正式收口与 120 Hz 逐物理步驻车峰值实测
- 正式维持“零摩擦固定圆柱法向支承 + 理想平面全向速度控制 + 作业期位姿保持反馈”方案，不恢复麦轮多滚子动力学，不新增定位与停车扰动子课题；已修正 [20261216_mecanum_base_modeling_analysis.md](file:///home/xiangchen/isaac/projects/mobile_manipulator/docs/research/experiments/exp03d_mobile_joint_greedy/20261216_mecanum_base_modeling_analysis.md) 中所有未经实测的性能倍数、深度图污染和 STM32 固件锁止表述，并采纳严谨论文表述。
- 在 [grasp_executor_6dof.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/tasks/grasp_executor_6dof.py) 中新增 120 Hz 逐物理步驻车漂移统计。覆盖本轮 M2D.5 全部 **`87` 次真实 PhysX 抓取执行**（88 幕基线中的 55 次 + 39 幕动作顺序/固定终点/探针中的 32 次，**0 物理碰撞**）：
  - **全过程平移峰值漂移**：范围 `0.78–1.54 mm`，中位数 **`1.34 mm`**，P95 **`1.53 mm`**，最大 **`1.54 mm`**；
  - **末步端点平移漂移**：范围 `0.11–0.55 mm`，中位数 **`0.50 mm`**，最大 **`0.55 mm`**；
  - **全过程偏航峰值漂移**：中位数 **`0.11°`**，最大 **`0.15°`**（末步最大 `0.11°`）。

### 1.2 代码修复与自动化单元测试（5/5 通过）
1. **修复 `or 1.0` 零值误判**（[mobile_baselines.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/tasks/mobile_baselines.py#L82-L147)）：改为显式 `_opt_float / _opt_int`（仅键缺失或值为 `None` 时回退，绝不吞掉合法 `0.0`）；
2. **修复 `B5` 选抓与执行错配 + 禁复用旧站位计划**（[mobile_baselines.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/tasks/mobile_baselines.py#L510-L815)）：按 `candidate_id` 严格核对并执行得分胜出候选；显式落盘 `decided_grasp_candidate_id`、`executed_grasp_candidate_id`、`forced_termination_reason`、`grasped_without_post_move_view` 与完整 `action_sequence_summary`；观察或移动失败后强制基于当前真实位姿重建 `DynamicActionSet` 后再判断是否收尾；
3. **修复非首选探针越界静默回退**：请求排名超出可行数时不再回退 `feasible[0]`，而是记为 `probe_sampling_status='rank_unavailable'`、`executed=False`、物理标签严格为 `None`；同时更正探针命名 `degN4_*` → `degN3hard_*`；
4. **严格隔离规划前/规划后特征**：在 [grasp_executor_6dof.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/tasks/grasp_executor_6dof.py#L270-L360) 与 [multiview_fusion.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/perception/multiview_fusion.py#L1010-L1085) 建立互斥白名单 `PRE_PLAN_CANDIDATE_FEATURE_WHITELIST` 与 `POST_PLAN_ONLY_FEATURE_KEYS`，在 `planner.plan()` 之前冻结不可变 `pre_plan_features` 快照（避免历史中 `ik_feasible=True` 后 `pv_by_flip[actual_flip]` 覆写污染），加入全局唯一主键 `record_uid`，并支持可选预算外候选抽样（`extra_unbudgeted_plan_sample=4`）；
5. **纯 CPU 单元测试**（[test_m2d5_fixes.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/tests/test_m2d5_fixes.py)）：**5/5 PASS**——覆盖 `0.0 / None / 缺失 / 阈值等号 / 略超阈值`，在历史 M2D-2 111 条可行候选上精确复现 **`43/111`** 高置信判定，验证规划前/后特征白名单互斥，以及 `B5b` 移后未复观抓掩蔽。

---

## 2. 同版本 8 策略 × 11 场景公平配对评测（88 幕真实 PhysX，0 碰撞）

原始落盘：
- [summary.json](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp03d_mobile_joint_greedy/20261216_193309_m2d5_baselines_exp03c_shelf35_oracle/summary.json)
- [paired_matrix.csv](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp03d_mobile_joint_greedy/20261216_193309_m2d5_baselines_exp03c_shelf35_oracle/paired_matrix.csv)

评测口径：`exp03c_shelf35`，`OracleSegmenter`（理想 2D 实例掩膜 + 渲染深度 + 零动态几何真值在线规划），全开放 6-DoF 臂自由度。严格区分：
- **初始局部可见主任务（`Vis8`，8 个场景）**：首帧原始目标像素实测 **`1,570 – 28,909 px`**（`S1a, S2a, S2b, S3a, S5, M2, M3, M4`）；
- **真零像素恢复扩展组（`Zpx2`，2 个场景）**：首帧原始目标像素实测均为 **`0 px`**（`S6, M1`）；
- **当前搜索范围内无解负对照（`S7`，1 个场景）**：`rawPx=3,428`，仅表明在当前有限采样与运动学搜索范围内无可行无碰方案（不声称全构型空间绝对不可达）。

### 2.1 八策略汇总对比（全部指标直接取自 `summary.json`，10 个可行场景等权均值）

| 策略 | 全部可行 (10) | 初始可见主任务 `Vis8` | 零像素恢复 `Zpx2` | 移动预算 / 移后复观规则 | `noPV` 次数 | `S7` 安全拒止 | 碰撞 | 平均视点 | 平均移底盘 | 平均平移 | 平均臂运动 | 平均综合代价 | 平均仿真时长 |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_1V_Direct` | `2/10 (20%)` | `2/8` | `0/2` | 固定底盘 / 1 视 | 0 | `1/1` | 0 | `1.00` | `0.00` | `0.000 m` | `4.10 rad` | `1.615` | `8.84 s` |
| `B2_FixedBase_FixedSeq` | `3/10 (30%)` | `3/8` | `0/2` | 固定底盘 / 定序 3 视 | 0 | `1/1` | 0 | `3.00` | `0.00` | `0.000 m` | `10.70 rad` | `4.606` | `19.29 s` |
| `B3_FixedBase_Adaptive` | `3/10 (30%)` | `3/8` | `0/2` | 固定底盘 / 自适应 ≤3 视 | 0 | `1/1` | 0 | `2.60` | `0.00` | `0.000 m` | `10.90 rad` | `4.235` | `20.17 s` |
| `B4_Staged_ObsThenMove` | `9/10 (90%)` | `7/8` | `2/2` | ≤1 次移动 / 移后必复观 | 0 | `1/1` | 0 | `2.80` | `0.90` | `0.113 m` | `17.40 rad` | `5.636` | `39.90 s` |
| **`B4b_Staged_2Moves`** | **`10/10 (100%)`** | **`8/8`** | **`2/2`** | **≤2 次移动 / 移后必复观** | 0 | `1/1` | 0 | `3.20` | `1.30` | `0.140 m` | `20.26 rad` | **`6.519`** | `46.18 s` |
| **`B5_Joint_Greedy`** | `9/10 (90%)` | **`8/8`** | `1/2` | ≤2 次移动 / 允沿用历史图 | `6` | `1/1` | 0 | `1.30` | `1.00` | `0.135 m` | `11.21 rad` | **`3.252`** | `30.60 s` |
| **`B5b_Joint_Greedy_ReqPostView`** | `9/10 (90%)` | **`8/8`** | `1/2` | **≤2 次移动 / 移后必复观** | **`0`** | `1/1` | 0 | `1.90` | `1.00` | `0.135 m` | `13.56 rad` | **`4.205`** | `34.86 s` |
| **`B6_Rule_Hybrid_InitDetect`** | **`10/10 (100%)`** | **`8/8`** | **`2/2`** | 首帧未检出→`B4`，否则→`B5` | `6` | `1/1` | 0 | `1.50` | `0.90` | `0.105 m` | `13.28 rad` | **`3.703`** | `34.80 s` |

- **动作—执行一致性审计**：全 88 幕中共有 `55` 次真实物理抓取（`55/55 PASS`，0 碰撞），其中 **`12` 次**实际执行了非规划排第 1 的高代理分候选（如 `S1a` 执行 `cand_10 (rank 4)`、`S3a/S5` 执行 `rank 2`），`decided_grasp_candidate_id == executed_grasp_candidate_id` 核验 **55/55（0 错配）**。

### 2.2 逐场景配对结果与关键发现

| 场景 | 首帧原始像素 | 分组 | `B3` | `B4` (1移) | `B4b` (2移) | `B5` (允历史图) | `B5b` (必复观) | `B6` (首帧分流) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1a_clear_shouldered_bottle` | `28,909` | `Vis8` | P (`2.50`) | **P (`2.50`)** | **P (`2.50`)** | P (`2.50`) | P (`2.50`) | P (`2.50`) |
| `S2a_front_occ_shouldered_bottle` | `1,570` | `Vis8` | P (`5.58`) | P (`6.32`) | P (`6.32`) | **P (`2.62`)** | **P (`2.62`)** | P (`2.62`) |
| `S2b_heavy_occ_can_wide_recovery` | `2,863` | `Vis8` | F (`4.46`) | P (`6.07`) | P (`8.03`) | **P (`2.92`)** | P (`4.48`) | P (`2.92`) |
| `S3a_deep30_mobile_advance` | `10,053` | `Vis8` | F (`2.57`) | P (`5.78`) | P (`5.77`) | **P (`3.04`)** | P (`4.65`) | P (`3.04`) |
| `S5_compound_hidden_obstacle` | `26,698` | `Vis8` | P (`5.97`) | P (`6.08`) | P (`6.08`) | **P (`2.67`)** | P (`4.26`) | P (`2.67`) |
| `M2_deep_lateral_corner_box` | `15,139` | `Vis8` | F (`4.40`) | P (`6.11`) | P (`6.11`) | **P (`2.89`)** | P (`4.48`) | P (`2.89`) |
| **`M3_deep_center_cluttered_can`** | `9,015` | `Vis8` | F (`2.58`) | F (`4.32`) | **P (`7.51`)** | **P (`4.64`)** | P (`6.22`) | P (`4.64`) |
| `M4_occ_hidden_trap_bottle` | `26,976` | `Vis8` | F (`4.76`) | P (`6.28`) | P (`6.27`) | **P (`2.85`)** | P (`4.45`) | P (`2.85`) |
| `S6_sidewall_view_grasp_conflict` | **`0`** | `Zpx2` | F (`4.77`) | P (`6.55`) | P (`8.60`) | **P (`4.42`)** | **P (`4.42`)** | P (`6.55`) |
| **`M1_front_barrier_lateral_pocket`** | **`0`** | `Zpx2` | F (`4.76`) | **P (`6.34`)** | P (`7.98`) | F (`3.97`) | F (`3.97`) | **P (`6.34`)** |
| `S7_truly_infeasible_buried` | `3,428` | 负对照 | 拒止 | 拒止 | 拒止 | 拒止 | 拒止 | 拒止 |

**客观科学结论（完全按修复后数据重新评估）**：
1. **`or 1.0` 修复显著改善 `B3/B4` 在易解场景上的效率**：`S1a` 上 `B3 / B4 / B4b` 均由原 `3 视 1 移 (cost 5.5–5.8)` 降至 **`1 视 0 移 (cost 2.50)`**，`B4` 总均值由 `5.963` 降至 `5.636`；
2. **等移动预算对照拆穿了 `M3` 归因**：`B4b_Staged_2Moves` 放开至 2 次移动上限后同样解出 `M3` 并达 **`10/10 (100%)`**，证明原 `B4` 在 `M3` 失败源于移动次数预算差异而非分阶段机制不能解 `M3`——但代价是综合成本飙升至 **`6.519`**（因 `B4b` 在 `S2b/S6/M1` 首次移后未触及 `15°` 阈值还会触发冗余第 2 移）；
3. **等移后复观对照拆解了 `B5` 的代价来源**：强制遵守移后必复观的 `B5b`（`noPV=0`）平均代价为 **`4.205`**，仍比 `B4 (5.636)` 低 **`25.4%`**、比 `B4b (6.519)` 低 **`35.5%`**（这部分是联合决策省去无谓初观与冗余二移的真实收益）；允许理想定位下直接沿用历史地图的 `B5`（`noPV=6`）进一步将代价降至 **`3.252`**（额外 `-22.7%`，属理想定位先验收益，论文必须明确声明）；
4. **Codex 首帧分流强规则 `B6` 独立验证成立**：`B6_Rule_Hybrid_InitDetect` 独立实测达成 **`10/10 (100%)`**、平均代价 **`3.703`**（与 Codex 事后回算 `3.687` 高度吻合）。因此**正式删除原报告中“只有 PPO 才能兼顾高成功率与低代价”的提前结论**；同时保留进一步研究的关键问题：`B6` 依赖极脆弱的“首帧精确 0 像素”二元开关（且在 `S6` 上仍多花 `48%` 冗余代价 `6.55 vs 4.42`），若扩展至更丰富的**首帧微露局部像素但姿态/隐患高度模糊**的真实货架场景，能否体现出强化学习相对手工分流规则的泛化优势，需留待下一轮新开发布局检验。

---

## 3. 动作顺序等预算对照、固定终点对照与探针复验（39 幕真实 PhysX，0 碰撞）

原始落盘：[20261217_100918_m2d3_action_order_exp03c_shelf35_oracle/summary.json](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp03d_mobile_joint_greedy/20261217_100918_m2d3_action_order_exp03c_shelf35_oracle/summary.json)

### 3.1 自主选位（含等 3 视预算 `O5b_MoveThen2Obs`）vs 固定终点对照

| 对照模式 | 场景 | `O4_ObsThenMove`（首→补→移→复） | `O5_MoveThenObs`（首→移→复） | `O5b_MoveThen2Obs`（首→移→复→补） | 核心解读 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| 自主选位（6 场景汇总） | `S1a,S3a,S5,S6,M1,M4` | **`6/6 (100%)`**, `c6.15`, `v3.0` | `5/6 (83.3%)`, `c4.28`, `v2.0` | `5/6 (83.3%)`, `c5.13`, `v2.67` | `S1a/S3a/S5/M4` 同 3 视时 `O5b` (`5.61–5.83`) 略省于 `O4` (`5.78–6.37`)；`M1` 上先移到错侧后补观依然失败 |
| **固定终点对照** | `S6`（固定终点 `(0.42,+0.23)`） | `PASS`, `c6.17`, `v3` | **`PASS`, `c4.41`, `v2`** | `PASS`, `c4.41`, `v2` | **剥离终点变化后**，省去移前冗余腕部观察净降 **`28.5%`** 代价 |
| **固定终点对照** | `M1`（固定终点 `(0.42,-0.21)`） | `PASS`, `c6.25`, `v3` | **`PASS`, `c4.46`, `v2`** | `PASS`, `c4.46`, `v2` | 同样省去 **`28.6%`** 代价；证明 `O4` 在自主 `M1` 上的胜出本质来自**移前观察改变了站位终点选择（方向消歧）** |

### 3.2 修复后 15 项探针严格审计（0 静默回退、0 碰撞）
- **7 项非首选指定排名探针**：`3` 项可行数充足按指定排名精确执行（`oracle_rank4_bottle`、`oracle_rank7_bottle`、`oracle_1v_occ_rank2_bottle`：`req==act`，**3/3 PASS**）；`3` 项超出当前可行数（`oracle_rank3_can_wide`、`oracle_rank2_box_tall`、`oracle_rank3_bottle_slim`）**严格标为 `probe_rank_unavailable`（`executed=False`，物理标签全为 `None`，0 静默回退）**；`1` 项无可行解（`oracle_rank2_can` -> `no_feasible_candidate`）；
- **8 项退化感知探针（`degN3mod_*` 与更正命名后的 `degN3hard_*`）**：`7` 项有解全部执行 **`7/7 PASS`**，`1` 项（`degN3mod_mvo_can`）被在线规划安全拦截为 `no_feasible_candidate`，全程 0 碰撞。

---

## 4. 第三章轻量离线试验：精确规划前（Pre-Plan）候选可行性排序对比

独立纯 CPU 评测脚本：[run_ch3_preplan_ranking_study.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/launch/experiments/exp03d_mobile_joint_greedy/run_ch3_preplan_ranking_study.py)  
原始落盘：
- 队列 A（历史 M2D 去漏特征 `1,542` 条）：[20261216_194302_ch3_preplan_ranking_historical_safe/summary.json](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp03d_mobile_joint_greedy/20261216_194302_ch3_preplan_ranking_historical_safe/summary.json)
- 队列 B-1（M2D.5 独立规划前快照、预算内 `1,818` 条）：[20261217_110146_ch3_preplan_ranking_pre_plan_snapshot/summary.json](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp03d_mobile_joint_greedy/20261217_110146_ch3_preplan_ranking_pre_plan_snapshot/summary.json)
- 队列 B-2（M2D.5 独立规划前快照、含预算外抽样 `2,258` 条）：[20261217_110231_ch3_preplan_ranking_pre_plan_snapshot/summary.json](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp03d_mobile_joint_greedy/20261217_110231_ch3_preplan_ranking_pre_plan_snapshot/summary.json)

### 4.1 关键防泄漏审计发现（主动排查并拦截）
在审查历史 1,542 条候选数据时，我们发现历史管线在 `ik_feasible=True` 后曾用 `pv_by_flip[actual_flip]` 覆写 `palm_*` 与 `contact_left/right_vis`（`ik_feasible=True` 时 `palm_vs_est_target_gap_m` 均值 `5.8 mm` vs `ik_feasible=False` 时 `6.6 mm`）。若直接纳入训练会造成隐蔽的规划后翻转泄漏！因此：
- **队列 A（历史 `1,542` 条）**：强制剔除全部 9 个规划后字段 **及** 全部 9 个受翻转覆写字段，仅使用 41 维（及 15 维紧凑候选级）100% 翻转不变的纯规划前特征；
- **队列 B（M2D.5 新采集 `2,258` 条）**：全部读取冻结于 `planner.plan()` 之前的独立 `pre_plan_features` 快照（含新增 `ceiling_headroom_m` 与无污染的规划前 `palm_*`，共 52 维全量 / 21 维紧凑候选级），逐条通过 `validate_pre_plan_features()` 校验；全部未执行样本物理标签 100% 为 `None`；
- **预算外候选（`> Top-16`）抽样统计**：在 440 条未进入旧 Top-16 预算的候选中，仅 **`4 / 440`（`0.91%`）** 通过 `L2–L4` 规划（对比预算内 **`354 / 1,818` = `19.47%`**），表明旧 `fast_score` Top-16 截断本身漏检极少，真正的核心优化点在于**有限规划预算（如 `K=1..5`）内如何把真正可行的候选排到最前面**。

### 4.2 严格按场景家族分组（LOCO）去重状态查询排序对比

> 注：为避免不同策略停在相同底盘位姿重复计权，下表展示**按机器人状态去重后的 Leave-One-Category-Out 折外结果**（全量查询趋势完全一致，详见各 `summary.json`）。`R@K` = 预算 `K` 内至少保留 1 条 `L2–L4` 可行路径的查询比例；`E[Plan]` = 找到首个可行候选所需的平均精确规划次数（单次规划约 `~100 ms` CPU）。

#### (a) 队列 A：历史 1,542 条去漏特征（11 场景家族 LOCO，去重可行查询 `n=42`）

| 排序方法 | ROC-AUC | PR-AUC | `R@1` | `R@2` | `R@3` | `R@5` | `R@8` | `E[Plan]` | MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Random` | `0.5000` | `0.1797` | `28.0%` | `42.5%` | `52.2%` | `66.7%` | `81.1%` | `4.761` | `0.4553` |
| `Heuristic_FastScore`（现行人工快排） | `0.7128` | `0.3654` | `45.2%` | `57.1%` | `66.7%` | `78.6%` | `90.5%` | `3.405` | `0.5999` |
| **`RM4D`**（纯运动学先验） | **`0.8310`** | **`0.4906`** | `61.9%` | `69.0%` | **`85.7%`** | **`97.6%`** | `97.6%` | **`2.119`** | `0.7416` |
| `LogReg_CompactCand`（15 维） | `0.7820` | `0.3862` | `66.7%` | `78.6%` | `78.6%` | `88.1%` | `95.2%` | `2.548` | `0.7604` |
| **`RankLinear_CompactCand`**（查询内成对线性） | `0.6703` | `0.2516` | **`69.0%`** | **`81.0%`** | `83.3%` | `88.1%` | `97.6%` | `2.214` | **`0.7835`** |
| `RankMLP_CompactCand`（查询内成对 MLP） | `0.7715` | `0.3736` | `50.0%` | `76.2%` | **`85.7%`** | `88.1%` | **`100.0%`** | `2.214` | `0.6856` |

#### (b) 队列 B-1：M2D.5 独立规划前快照、预算内 1,818 条（10 场景家族 LOCO，去重可行查询 `n=53`）

| 排序方法 | ROC-AUC | PR-AUC | `R@1` | `R@2` | `R@3` | `R@5` | `R@8` | `E[Plan]` | MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Random` | `0.5000` | `0.1675` | `22.9%` | `36.0%` | `45.7%` | `62.0%` | `78.2%` | `5.212` | `0.4066` |
| `Heuristic_FastScore`（现行人工快排） | `0.7165` | `0.3874` | `49.1%` | `62.3%` | `81.1%` | `88.7%` | `94.3%` | `2.623` | `0.6525` |
| **`RM4D`**（纯运动学先验） | `0.8187` | `0.4094` | `52.8%` | `58.5%` | **`84.9%`** | **`96.2%`** | `98.1%` | `2.340` | `0.6759` |
| `LogReg_CompactCand`（21 维含顶板/掌部） | `0.8128` | `0.3835` | `43.4%` | `62.3%` | `69.8%` | `90.6%` | `96.2%` | `2.755` | `0.6131` |
| **`MLP_RawFull`**（52 维全量规划前快照） | `0.7862` | `0.3268` | `49.1%` | **`75.5%`** | **`84.9%`** | `92.5%` | **`100.0%`** | **`2.151`** | `0.6830` |
| **`RankLinear_CompactCand`**（查询内成对线性） | `0.7477` | `0.2881` | **`56.6%`** | `66.0%` | `77.4%` | `88.7%` | `96.2%` | `2.453` | **`0.6940`** |
| **`RankMLP_CompactCand`**（查询内成对 MLP） | **`0.8540`** | **`0.4818`** | `32.1%` | `64.1%` | `79.2%` | `90.6%` | `98.1%` | `2.528` | `0.5730` |

#### (c) 队列 B-2：含预算外抽样 2,258 条（去重 `n=53`，含 440 条 `>Top-16` 候选）
- 同样趋势高度一致：`RankMLP_CompactCand` 保持最高全局区分度（`ROC 0.8529 / PR 0.4246` vs `RM4D 0.8434 / 0.3941` vs `FastScore 0.7588 / 0.3800`）；`RankLinear_CompactCand` 保持最高 `R@1 (54.7%)` 与 `MRR (0.6777)`；`RM4D` 在 `R@5 (96.2%)` 与 `E[Plan] (2.415)` 上依然稳健（对比 `Random 6.493`，节省 `62.8%` 规划调用）。

### 4.3 对第三章路线的诚实评估
1. **现行人工 `fast_score` 明显次优**：在所有三个队列中，纯 `RM4D` 的 `ROC/PR`、`R@3–R@5` 和 `E[Plan]` 均显著超过现行人工 `fast_score`（原因在于 `fast_score` 对掌部/走廊权重过高，而当前 `947/1,464 = 64.7%` 的规划失败来自 `L2_ik_feasible`）；
2. **学习型排序在当前小样本下有真实信号，但尚未全面碾压纯 `RM4D`**：
   - 在引入无污染 `ceiling_headroom_m` 与规划前 `palm_*` 后，`RankMLP` 全局判别力跃升至 `ROC 0.854 / PR 0.482`（超过 `RM4D` `+0.035 / +0.072`），`MLP_RawFull` 在 `R@2` 领先 `RM4D` `+17.0 pp`（`75.5% vs 58.5%`）并将 `E[Plan]` 降至 `2.151`（比 `FastScore` 少 `18.0%`、比 `Random` 少 `58.7%`），`RankLinear` 保持最高 `R@1` 与 `MRR`；
   - 但在 `R@5` 上，仅 10–11 个固定场景家族的数据规模尚不足以让学习模型稳定超过 `RM4D (96.2–97.6%)`，且当前标量特征缺乏**面向 `L3` 碰撞的显式预抓取/肘部障碍距离与侧壁净空特征**（`RM4D` 对动态障碍物完全盲区，这正是 `492` 条 `L3` 拒绝中学习模型未来最有希望显著超越 `RM4D` 的地方）。

---

## 5. 场景资产升级预研：独立三层真实仓储/超市货架 `exp04_rack35 / exp04_rack30`

应导师/用户 GUI 审阅反馈，在**严格保持 `exp03c_shelf35 / exp03c_shelf30` 零改动**的前提下，已新建面向 M3/M4 正式实验与论文配图的独立三层工业/超市货架场景（[unified_shelf_scene.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/scene/unified_shelf_scene.py)、[scene_cfg.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/scene/scene_cfg.py)）：
- **结构与配色**：四根贯通深炭灰钢立柱（`z=0→1.30 m`，配底座脚板与顶帽）+ 浅灰哑光三层层板/侧板/贯通背板 + 深灰加强纵横梁；第一层 `z=0.10 m` 前沿内缩 `12 mm`，第二层操作腔体与 M2C/M2D 逐毫米一致（`z=0.50 m`，`35/30 cm` 净空），第三层 `z=0.87→1.25 m`；
- **室内与层内照明**：仅挂于 `/World/Scene/Lights` 下新增室内 `DomeLight` + 前上方过道斜射补光 + 三层顶板下沿暖白线形 LED 灯带与发光灯条，彻底解决旧场景货架内腔全黑阴影问题（不影响旧场景 `/World/Light`）；
- **定量净空与 GUI 实测**：在全合法工作区 `base_x ∈ [0.16, 0.62] m` 内最小外部净空 `≥ 22.0 mm`（通过 `18 mm` 门槛），全部 5 组标准腕部视角净空 `59.9–122.2 mm`，且全深度（`8–36 cm`）抓取×抽出联合 RM4D 最优站位位于 `0.19–0.41 m`（对货架可达性零负面影响；开放桌面场景 A 仍保留底部掏空支持 `0°` 顶抓）；`exp04_rack35` GUI 实测 `S6 / M1` **`2/2 PASS`，0 碰撞**。

---

## 6. 下一阶段评审待拍板事项（暂不启动大规模 PPO 训练）

当前 M2D.5 全部修复、公平对照与规划前离线试验已收口，独立未见布局 `H1–H4` 继续保持零接触封存。建议结合本报告与 Codex 开展新一轮评审，重点决定以下三项后再进入 M3（以及是否合并提交 M2D + M2D.5）：
1. **第三章（Ch.3）定位拍板**：
   - *选项 1（深化规划前学习排序）*：补充面向 `L3` 障碍/侧壁碰撞的规划前几何特征（预抓取点/退后通道/侧壁净空），在 `exp04_rack35` 随机化多布局（50–80 组不同障碍/深浅/多物体）上采用 Top-heavy 排序损失（如 LambdaRank / ListNet）验证能否在 `R@1–R@5` 与 `E[Plan]` 上稳定全面超越 `RM4D`；
   - *选项 2（稳健工程底座）*：将 `RM4D` + 轻量校准/规则重排作为第三章工程与建模基础，将主要学习创新聚焦于第四章多步协同决策。
2. **第四章（Ch.4）强基线与新开发布局检验**：
   - 鉴于 `B6_Rule_Hybrid_InitDetect` 在当前 10 个开发场景上已达 `10/10 (cost 3.70)`，建议在启动正式 PPO 训练前，先在 `exp04_rack35` 上构造 **15–20 个覆盖“首帧微露像素但方向/隐患模糊、非对称 vs 对称遮挡、多杂物夹道”的新开发布局**（继续封存 `H1–H4`），先测 `B4b / B5 / B5b / B6` 在新分布上的真实失效与代价空间，确认存在清晰可学习增益后再小规模试训 Shared-Scorer Masked PPO。
3. **工程细节**：确认在进入 M3 前落地“观察结束后若 `q_cur -> q_transit` 经 USD 校验无碰则直连过渡，不再强制折返 `q_home`”的动作自然度优化（保持规划基准不变、仅优化无碰执行衔接）。
