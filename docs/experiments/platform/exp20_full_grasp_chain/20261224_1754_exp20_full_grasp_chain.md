# exp20 预测感知下的 C06 货架完整抓取规划与离线独立核验

2026-12-24 · platform · exp20_full_grasp_chain · Q4 · Q5 · Q12 · 待复核

## 结论与边界

本轮严格遵循 [exp20 任务书](../../../handoffs/2026-12/20261224_1717_gemini_exp20_full_chain.md)，在不改动任何公共源码、控制器、执行器、碰撞资产、根目录四份长期研究文档及历史归档的前提下，基于 [exp18 第四轮](../exp18_sync_observation/20261224_1633_exp18_r4_complete.md) 冻结的 C06 真实 `O`/`F1` 观测与预测感知产物（排除 `F0` 与一切仿真真值），完成了 20A 输入绑定与货架参数勘误、20B 单次小规模 GPU 完整抓取规划（`env_curobo`，总计 8 个候选各调用 1 次）及 20C 独立几何/感知安全核验与执行路径对照。**全程离线，`Isaac Sim` 启动次数为 `0`，始终保持 `eligible_for_physical_submission = False`、`physical_executed = None`、`physical_success = None`。**

核心结论：

1. **两组各有几条完整计划（严格四层并列区分）**：
   - **`single_view_F1`（4 候选）**：cuRobo 完整生成 5 个运动段 = **`2/4`**（`0030`、`0035`）；规划器内部 OBB 审计通过 = **`1/4`**（仅 `0035`）；20C 独立未裁剪几何核验通过 = **`1/4`**（仅 `0035`，水平抽出末整杯最大 `x = 0.85490 m`，距货架前沿 `0.90 m` 净空 `+45.097 mm`，外抬 `dz = 120.0 mm`）；同源 `B2_1v_F1` 感知安全核验（`require_sensor_evidence`）通过 = **`0/4`**（全为 `INSUFFICIENT_EVIDENCE`，`0` 直接 B2 冲突）。
   - **`dual_view_O_F1`（4 候选）**：cuRobo 完整生成 5 个运动段 = **`1/4`**（`0037`）；规划器内部 OBB 审计通过 = **`1/4`**（`0037`）；20C 独立未裁剪几何核验通过 = **`1/4`**（`0037`，抽出末最大 `x = 0.85481 m`，前沿净空 `+45.187 mm`，外抬 `dz = 120.0 mm`）；同源 `B2_2v_O_F1` 感知安全核验通过 = **`0/4`**（全为 `INSUFFICIENT_EVIDENCE`，`0` 直接 B2 冲突；`0037` 水平抽出段持物球体存在 `1` 处扫掠膨胀风险 `swept_envelope_risk = 1`）。
   - **关键发现（预抓成功不代表全链可行）**：两组在 18C 仅做预抓规划时的首解 **`0030`**（单视 rank 3）与 **`0025`**（双视 rank 2）在完整货架取出链中**均受阻**——`0030` 虽生成 5 段，但在微抬与抽出阶段 `xarm_link5` 侵入货架顶板 `Shelf/Ceiling`（独立 OBB 最小净空 `-3.504 mm`，首次低于 `3.0 mm` 门限在 `4_micro_lift` 样本 48 为 `2.812 mm`）；`0025` 在 `2_approach_linear` 后于 `L4_micro_lift` 规划失败。反而排序靠后的 `0035`（单视 rank 4）与 `0037`（双视 rank 3）以更大顶板裕度（`9.491 mm` / `32.733 mm`）通过了全部 7 段独立未裁剪几何审计。
2. **20B 场景接入边界（诚实标注）**：`CuRoboGraspPlanner.plan_grasp` 在本轮 GPU 优化中为**盒体规划模式**（37 已知静态货架盒 + 0 观测聚类障碍盒 + 预抓阶段预测目标代理盒，**未将 B2 ESDF 送入 GPU 优化器**），随后在 20C 于各自同源 B2 ESDF 上执行全部位与未裁剪持物球体的独立安全复核，不宣称 ESDF 已进入 GPU 优化。
3. **已有执行器 `execute_grasp_6dof` 能否原样执行**：**不能直接安全原样执行。** 现有 `to_trajectory_plan_compatible()` + `execute_grasp_6dof` 将 `free_to_pregrasp` 的 `58–61` 个稠密航点压缩为 `3` 点两段折线（丢弃 `55–58` 点，占 `94.8%–95.1%`），并将 `approach_linear`、`micro_lift`、`post_lift` 压缩为 `2` 点端点直线、将 `shelf_extract` 降采样为 `11–15` 点。尽管在本批无货架内邻物阻挡的 C06 轨迹上压缩前后几何裁决未翻转（旧 18C 预抓最大关节 `L2` 偏差 `0.000603–0.005832 rad`、TCP `0.3575–1.9482 mm`；新 20B 最大 `0.006289 rad`、TCP `3.0587 mm`），但 20C 合成避障反例（`test_04`）已证明：当稠密路径存在中段绕障弯弧时，摘要丢弃中间航点（丢失 `18` 点）可使独立核验从 `dense_geom_ok = True` 翻转为 `dispatched_geom_ok = False`（硬穿透）。此外 `execute_grasp_6dof` 原逻辑遇到未知 `retract_mode` 会静默落入 `else` 执行开放桌面垂直抬升，且未将 `88 mm -> pregrasp` 预开度段纳入统一核验。
4. **未验证物理项与安全边界**：本轮全部为离线几何与感知审计，**真实接触建立、夹指摩擦与微滑移、持物 2 s 稳定性、以及相邻开度（`<= 2 mm` 离散步长）之间的连续扫掠包络与夹爪背隙**均未验证；双视虽将夹指已知自由覆盖显著提升（例如预抓段 `47.1% -> 84.7%`、抽出段持物 `6.0% -> 48.5%`），但腕部盲区、图外机械臂后段与底盘（`100% OOB`）仍导致 `require_sensor_evidence` 下保持 `INSUFFICIENT_EVIDENCE`。

## 问题、对照与判据

1. **核心研究问题**：针对 [18D/19D 复核及货架接口勘误](../../../reviews/2026-12/20261224_1717_exp18d_19d_pre20.md) 暴露的三个接口风险（货架前沿 `0.80 vs 0.90 m` 与 `shelf_horizontal` 回退 `vertical`、预抓成功向全链延伸的未知阻塞、以及稠密规划轨迹与 `execute_grasp_6dof` 摘要下发路径不一致），验证：
   - C06 从真实 `F1` 观测末态能否经 `CuRoboGraspPlanner.plan_grasp` 生成包含预开度、预抓、进指、闭合、微抬、水平抽出、货架外抬升的完整货架取出计划；
   - 各候选在哪些阶段因运动学/规划失败、独立未裁剪几何冲突或 B2 感知未知区受阻；
   - 完整 `segments`、`to_trajectory_plan_compatible()` 摘要与 `execute_grasp_6dof` 实际下发折线之间存在何种偏差及碰撞裁决风险。
2. **严格四层并列判据（禁止混同）**：
   - **层 1（规划完整段 `curobo_plan_complete`）**：必须同时存在且非空：`free_to_pregrasp`、`approach_linear`、`micro_lift`、`shelf_extract`、`post_lift`；缺失任意关键段不得记为完整计划。
   - **层 2（规划器内部 OBB 审计 `curobo_internal_obb_valid`）**：沿用 `CuRoboGraspPlanner` 内部 `require_held_object_check=True`、`check_closing_sweep=True` 判定（其中 GPU `micro_lift` 使用默认 `bottom_trim_m = 0.008 m`）。
   - **层 3（20C 独立未裁剪几何审计 `independent_untrimmed_geom_audit_ok`）**：纯 CPU 逐段独立校验有限值、段首尾关节连续性（`<= 1e-3 rad`）、舒适限位、连续自适应细分 + 真实 FK 中点、18D 同口径开度离散扫描（`<= 2.0 mm`）、19D 同口径固定底盘 6 形状外部静障（`2.0 mm` 门限，与机械臂自碰 `3.0 mm` 严格分离）、**未裁剪持物包络（`bottom_trim_m = 0.0 m`）**（微抬允许起点贴近底板且禁止任意穿底板，抽出与外抬全段净空达标）、进指段禁用过粗目标盒时的在线点云与掌部 OBB 替代核验、以及抽出末整体 `max_x < 0.90 m` 与外抬 `dz >= 100 mm`。
   - **层 4（同源 B2 感知安全状态 `perception_b2_safety_status`）**：在各自 `B2_1v_F1` / `B2_2v_O_F1` 上按 `require_sensor_evidence` 逐部位（`fingers`、`wrist`、`arm_links`、`base`、`held_object`）统计 `known_free`、`direct_conflict`、`unknown_in_bounds`、`out_of_bounds`、`map_inconsistent`、`swept_envelope_risk`，绝不将未知或图外提升为自由。

## 配置、版本、数据划分与预算

- **基线与隔离**：分支 `research/active-view-ppo`，`HEAD = 6839a1d`（零 Git 写操作）；`mobile_manipulator/` 公共源码、控制保护、执行器、碰撞资产及历史冻结归档零改动；新增代码仅限于 `launch/experiments/exp20_full_grasp_chain/` 与 `tests/perception/test_exp20_full_grasp_chain.py`。
- **冻结输入与 20A 勘误**：
  - 主输入：`generated/experiments/exp18_sync_observation/20261224_154500_exp18_r4_complete/`（`manifest.sha256` 69 项校验通过）。仅复用同幕 `O`（`c5c7a845...`）与 `F1`（`1d9cfa38...`），**`F0` 不参与**，零仿真真值。
  - 统一 `F1` 起步实测态：`q_F1 = [0.0361037, -0.4449683, -0.6128554, 0.1041320, -0.3611797, -0.0919482]` rad，`base_pose_w = (0.280507, -0.000014, -0.000054)`，`measured_opening_mm = 88.00 mm`。
  - **货架退出参数勘误（`20a/input_diff_manifest.json`，未改动旧文件）**：依据 `build_constrained_shelf_scene_cfg('exp04_rack35_mixed')` 与 37 个冻结静态结构盒（`Floor` / `Ceiling` `x ∈ [0.90, 1.35]`，`Floor z ∈ [0.48, 0.50]`，`Ceiling z ∈ [0.85, 0.87]`，`Post_FL/FR` 前沿 `0.90 m`），将 `shelf_front_edge_x` 从 `0.80 m` 勘误为 **`0.90 m`**，将 `retract_mode` 从 `shelf_horizontal` 勘误为 **`shelf_extract`**（拒绝未知模式且禁止回退 `vertical`）。按公共适配器从本组预测几何和点云 `p99` 后缘复算，全部 8 个候选的 `extract_clear_x_m` 精确右移 **`+100.0 mm`**（如 `0035: 0.68945 -> 0.78945 m`，`0037: 0.67798 -> 0.77798 m`），且对 8 个候选的抓姿几何与 `allowed_flips = [False, True]` **零影响**。
  - **抓姿对账与宽/径区分**：全部 8 个候选从冻结记录复建 `GraspPose6D` 的 EEF/TCP 位置对账误差 `< 0.001 mm`、旋转误差 `<= 0.00004°`、预抓开度误差 `0.0 mm`；显式区分候选局部夹宽（`33.08–42.34 mm`，杯壁/杯口局部厚度）、预抓开度（`56.98–66.24 mm`）、实测起步开度（`88.00 mm`）、最大机械开度（`88.00 mm`）、规划安全夹宽上限（`80.00 mm`）与整杯预测代理直径（单视 `80.882 mm` / 双视 `80.826 mm`）。4 条冻结 18C 预抓轨迹起终点均验证通过（起点误差 `3e-8 rad`，终点 `0.0007 mm / 0.0°`）。
  - **B2 观测环境体素说明**：排除 37 静障 `<= 25 mm` 邻域后，`B2_1v_F1` 剩 `2` 个、`B2_2v_O_F1` 剩 `7` 个残余占据体素（位于预测杯体边缘 `11–29 mm` 处，未形成独立邻物盒，`n_clustered_obstacle_boxes = 0`），原样保留于 B2 供 20C ESDF 独立核验。
- **20B GPU 规划预算与配置**：
  - 宿主机单卡 `NVIDIA GeForce RTX 2060`（6 GiB，运行前确认无 Isaac 占用，CUDA 13.4 / Driver 13.0 / Warp 1.18.0 / `curobo 0.8.0.post1.dev43`），`env_curobo` 串行单次批次，总调用 `8/8` 候选，初始化 `10.004 s`，全批次壁钟约 `35 s`，峰值显存 **`184.25 MB`**。
  - 规划参数：`seed = 42`、`limit_mode = "comfort"`、`max_free_attempts = 2`、内部其余段默认重试 `3` 次、锁定冻结 `selected_flip_180 = False`（均已验属于 `allowed_flips`）、`pregrasp_clearance = 5 mm`、`approach / extract / self_clearance = 3 mm`、`require_held_object_check = True`、`check_closing_sweep = True`。
  - 逐段参与几何说明：
    - `1_free_to_pregrasp`：GPU 含 37 静障盒 + 0 观测邻物盒 + 预测目标代理盒（启用）；20C 补加同源 B2 ESDF。
    - `2_approach_linear`：GPU 含 37 静障盒 + 0 观测邻物盒，禁用过粗整杯代理盒；20C 执行在线目标点云碰撞与掌部-目标 OBB 替代核验 + 同源 B2 ESDF，并明示背面遮挡缺口。
    - `3_closing_sweep`：预抓位→抓取位开度闭合扫掠（仅允许两指内腔预期夹持区接触目标，20C 复核外部静障扫掠与 B2 ESDF）。
    - `4_micro_lift`：GPU 附着预测目标代理球体（`bottom_trim_m = 0.008 m`）；20C 采用**未裁剪全包络（`bottom_trim_m = 0.0 m`）**进行 OBB 与 B2 ESDF 独立复核。
    - `5_shelf_extract` & `6_post_lift`：GPU 与 20C 均采用未裁剪持物代理（`bottom_trim_m = 0.0 m`）；20C 额外校验抽出末 `max_x < 0.90 m`、外抬 `dz >= 100 mm` 及同源 B2 ESDF。

## 样本、分母、结果与异常

### 1. 候选 × 7 阶段总览与四层并列裁决表（共 8 候选）

| 组别 | 候选 ID (原序) | 规划完整 (5段) | 规划内部 OBB | 20C 独立未裁剪几何 | B2 感知 (`require_sensor`) | 物理资格 | 首阻层与原因 | 0预开 | 1预抓 | 2进指 | 3闭合 | 4微抬 | 5抽出 | 6外抬 | 20B 耗时 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1v_F1` | `0022` (#1) | 否 (0/5) | 否 | 否 | `INSUF` | `False` | 规划 `L3_transit_pregrasp` | G✓/B? | ✗ | — | — | — | — | — | 867 |
| `1v_F1` | `0029` (#2) | 否 (0/5) | 否 | 否 | `INSUF` | `False` | 规划 `L3_transit_pregrasp` | G✓/B? | ✗ | — | — | — | — | — | 870 |
| `1v_F1` | **`0030`** (#3, 18C首解) | **是 (5/5)** | **否** | **否** | `INSUF` | `False` | 几何 `4_micro_lift` (`link5↔Ceiling`, `2.812<3.0mm`, 最小 `-3.504mm`) | G✓/B? | G✓/B? | G✓/B? | G✓/B? | **G✗**/B? | **G✗**/B? | G✓/B? | 5188 |
| `1v_F1` | **`0035`** (#4) | **是 (5/5)** | **是** | **是** | `INSUF` | `False` | 感知 `0_pre_opening` (`B2` 未知/图外) | G✓/B? | G✓/B? | G✓/B? | G✓/B? | G✓/B? | G✓/B? | G✓/B? | 5287 |
| `2v_O_F1` | `0002` (#1) | 否 (0/5) | 否 | 否 | `INSUF` | `False` | 规划 `L3_transit_pregrasp` | G✓/B? | ✗ | — | — | — | — | — | 854 |
| `2v_O_F1` | **`0025`** (#2, 18C首解) | 否 (2/5) | 否 | 否 | `INSUF` | `False` | 规划 `L4_micro_lift` (`curobo_micro_lift_failed`) | G✓/B? | G✓/B? | G✓/B? | G✓/B? | **✗** | — | — | 3197 |
| `2v_O_F1` | **`0037`** (#3) | **是 (5/5)** | **是** | **是** | `INSUF` | `False` | 感知 `0_pre_opening` (`B2` 未知/图外) | G✓/B? | G✓/B? | G✓/B? | G✓/B? | G✓/B? | G✓/B? | G✓/B? | 5171 |
| `2v_O_F1` | `0045` (#4) | 否 (0/5) | 否 | 否 | `INSUF` | `False` | 规划 `L3_transit_pregrasp` | G✓/B? | ✗ | — | — | — | — | — | 858 |

> 注：`G✓/G✗` = 20C 独立未裁剪几何核验通过/冲突；`B?` = 同源 B2 ESDF `INSUFFICIENT_EVIDENCE`（全批 8 候选全部可达段 `direct_conflict = 0`）；`✗` = 规划器在该段失败；`—` = 前段失败未到达（严禁伪造后段起点）。固定底盘 6 形状外部静障两组均通过（最小净空 `+312.3245 mm`，`base_footprint/collisions ↔ Tier2_FrontBeam`，门限 `2.0 mm`，0 违规）。

### 2. 可达候选的逐段几何、连续性、工具轴、持物未裁剪包络与 B2 感知明细

对进入运动规划的 4 个候选（`1v:0030`、`1v:0035`、`2v:0025`、`2v:0037`），所有已生成段的段首尾关节连续性最大跳变均 `<= 1.19e-7 rad`、终点实际 FK 位置误差 `<= 0.0010 mm`（20B 内部报告 `<= 0.0006 mm / 0.0°`）、`approach_linear` 沿工具 `+Z` 轴方向对准误差 `<= 0.00022°`（侧向偏差 `0.764–0.915 mm`，工具轴倾角漂移 `0.040–0.055°`）、全部采样点零舒适/硬件限位越界：

| 候选 | 阶段 (航点/细分或步长) | 实际门限 (静/自 mm) | 臂静障最小净空与最近对 (mm) | 自碰最小 (mm) | 目标或未裁剪持物净空 (mm) | B2 夹指已知自由 (col/unk/inc) | B2 腕部/持物已知自由 (col/swp) |
| :--- | :--- | :---: | :--- | :---: | :--- | :--- | :--- |
| `1v:0030` | `0_pre_open` (`88.0→61.77`, 1.87mm) | 2.0/3.0 | `+87.636` | `215.704` | 目标 `153.758` | `0/480` (0/480/0) | — |
| `1v:0030` | `1_pregrasp` (58/162) | 5.0/3.0 | `+18.354` (`link5↔Ceiling`) | `212.335` | 目标 `43.868` | `2190/5184` (0/2773/221) | 腕 `880/5832` (0/0) |
| `1v:0030` | `2_approach` (39/77) | 3.0/3.0 | `+17.421` (`link5↔Ceiling`) | `212.335` | 替代核验✓ (掌 `18.593`, 夹点 1864) | `1106/2464` (0/533/1058) | 腕 `545/2772` (0/0) |
| `1v:0030` | `3_closing` (`61.77→37.87`, 1.99mm) | 3.0/3.0 | `+39.066` (`sweep↔Floor`) | `220.666` | 仅预期夹持区接触 (1864 点) | `152/416` (0/200/173) | — |
| `1v:0030` | **`4_micro_lift`** (39/77) | 3.0/3.0 | **`-3.504` (`link5↔Ceiling`, 首违 `2.812`)** | `212.173` | 持物非支撑 `90.546`; 支 `0.0→40.0` | `463/2464` (0/690/1746) | 腕 `446/2772`; 持 `0/2079` (0/0) |
| `1v:0030` | **`5_extract`** (58/149) | 3.0/3.0 | **`-3.504` (`link5↔Ceiling`, 首违 `-3.504`)** | `212.172` | 持物非支撑 `59.748`; 支 `35.44` (`40→53.48`) | `984/4768` (0/2797/1067) | 腕 `646/5364`; 持 `401/4023` (0/0) |
| `1v:0030` | `6_post_lift` (39/77) | 3.0/3.0 | `+96.424` (`link6↔Ceiling`) | `197.141` | 持物非支撑 `60.0`; 支 `44.763` (`58.53→124.69`) | `0/2464` (0/2464/0) | 腕 `0/2772`; 持 `0/2079` (0/0) |
| `1v:0035` | `0_pre_open` (`88.0→63.24`, 1.91mm) | 2.0/3.0 | `+87.636` | `215.704` | 目标 `153.766` | `0/448` (0/448/0) | — |
| `1v:0035` | `1_pregrasp` (58/151) | 5.0/3.0 | `+33.896` (`link5↔Ceiling`) | `215.704` | 目标 `33.151` | `2274/4832` (0/2051/554) | 腕 `752/5436` (0/0) |
| `1v:0035` | `2_approach` (20/48) | 3.0/3.0 | `+33.085` (`link5↔Ceiling`) | `224.139` | 替代核验✓ (掌 `8.420`, 夹点 1395) | `614/1536` (0/432/815) | 腕 `345/1728` (0/0) |
| `1v:0035` | `3_closing` (`63.24→39.34`, 1.99mm) | 3.0/3.0 | `+44.744` (`sweep↔Floor`) | `229.806` | 仅预期夹持区接触 (1395 点) | `194/416` (0/193/125) | — |
| `1v:0035` | `4_micro_lift` (39/77) | 3.0/3.0 | `+9.491` (`link5↔Ceiling`) | `224.250` | 持物非支撑 `90.806`; 支 `0.0→40.0` | `684/2464` (0/642/1583) | 腕 `339/2772`; 持 `0/2079` (0/0) |
| `1v:0035` | `5_extract` (58/146) | 3.0/3.0 | `+9.491` (`link5↔Ceiling`) | `218.930` | 持物非支撑 `60.0`; 支 `40.0` (`40→44.90`) | `1082/4672` (0/2479/1254) | 腕 `619/5256`; 持 `238/3942` (0/0) |
| `1v:0035` | `6_post_lift` (39/77) | 3.0/3.0 | `+88.771` (`link6↔Ceiling`) | `207.204` | 持物非支撑 `60.0`; 支 `44.745` (`44.90→120.0`) | `0/2464` (0/2464/0) | 腕 `0/2772`; 持 `58/2079` (0/0) |
| `2v:0025` | `0_pre_open` (`88.0→59.22`, 1.92mm) | 2.0/3.0 | `+87.636` | `215.704` | 目标 `153.972` | `183/512` (0/329/0) | — |
| `2v:0025` | `1_pregrasp` (58/165) | 5.0/3.0 | `+9.189` (`link5↔Ceiling`) | `207.879` | 目标 `45.866` | `4534/5280` (0/718/28) | 腕 `1171/5940` (0/0) |
| `2v:0025` | `2_approach` (39/77) | 3.0/3.0 | `+8.165` (`link5↔Ceiling`) | `207.879` | 替代核验✓ (掌 `20.331`, 夹点 2181) | `2140/2464` (0/273/117) | 腕 `757/2772` (0/0) |
| `2v:0025` | `3_closing` (`59.22→35.32`, 1.99mm) | 3.0/3.0 | `+41.336` (`sweep↔Floor`) | `217.095` | 仅预期夹持区接触 (2181 点) | `234/416` (0/144/84) | — |
| `2v:0037` | `0_pre_open` (`88.0→57.71`, 1.89mm) | 2.0/3.0 | `+87.636` | `215.704` | 目标 `153.957` | `194/544` (0/350/0) | — |
| `2v:0037` | `1_pregrasp` (58/149) | 5.0/3.0 | `+44.080` (`link6↔Ceiling`) | `215.704` | 目标 `31.174` | `4040/4768` (0/719/9) | 腕 `1557/5364` (0/0) |
| `2v:0037` | `2_approach` (39/77) | 3.0/3.0 | `+41.891` (`left_finger↔Floor`) | `226.294` | 替代核验✓ (掌 `8.680`, 夹点 2487) | `2006/2464` (0/414/91) | 腕 `1327/2772` (0/0) |
| `2v:0037` | `3_closing` (`57.71→33.81`, 1.99mm) | 3.0/3.0 | `+41.891` (`sweep↔Floor`) | `231.719` | 仅预期夹持区接触 (2487 点) | `189/416` (0/177/96) | — |
| `2v:0037` | `4_micro_lift` (39/77) | 3.0/3.0 | `+32.733` (`link5↔Ceiling`) | `226.354` | 持物非支撑 `91.056`; 支 `0.0→40.0` | `1021/2464` (0/541/1124) | 腕 `1147/2772`; 持 `15/2079` (0/0) |
| `2v:0037` | `5_extract` (39/122) | 3.0/3.0 | `+32.733` (`link5↔Ceiling`) | `218.272` | 持物非支撑 `60.0`; 支 `40.0` (`40→51.75`) | `2610/3904` (0/894/400) | 腕 `986/4392`; 持 `1596/3294` (**0/swp=1**) |
| `2v:0037` | `6_post_lift` (39/77) | 3.0/3.0 | `+97.444` (`link6↔Ceiling`) | `203.629` | 持物非支撑 `60.0`; 支 `44.857` (`51.75→120.0`) | `689/2464` (0/1775/0) | 腕 `0/2772`; 持 `1462/2079` (0/0) |

- **抽出与外抬物体出界校验**：`0030`、`0035`、`0037` 在 `5_shelf_extract` 末预测整杯最大 `x` 分别为 `0.85490 m`、`0.85490 m`、`0.85481 m`，均严格位于货架前沿 `0.90 m` 之外（净空 `+45.097 / +45.097 / +45.187 mm > 0`），`6_post_lift` 末垂直抬升 `dz = 120.0 mm >= 100.0 mm`。
- **B2 图外（OOB）与局部不一致**：所有运动段中 `base` 球体 `100%` 位于 B2 局部盒外（`OOB`），`arm_links` 大部位于盒外（如 `0037` 预抓段 `8548/10132` 球 `OOB`）；`0037` 相比 `0035` 在夹指与持物区的 B2 已知自由比例大幅提升，但全链仍因图内未知与图外无传感证据保持 `INSUFFICIENT_EVIDENCE`，且 `0037` `5_shelf_extract` 存在 `1` 处持物扫掠膨胀风险（`swept_envelope_risk = 1`，`direct_conflict = 0`）。
- **路径与货架侧视图及 8×7 阶段矩阵**：见 [exp20_shelf_side_view_and_stage_matrix.png](../../../../generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain/viz/exp20_shelf_side_view_and_stage_matrix.png)。

### 3. 20C 执行器下发路径一致性对照（`segments` vs `to_trajectory_plan_compatible()` vs `execute_grasp_6dof`）

离线重建 [execute_grasp_6dof](../../../../mobile_manipulator/tasks/grasp_executor_6dof.py#L350) 实际下发的关节折线，并对**每一条压缩/降采样折线重新执行独立 OBB 几何核验**（不继承原路径通过标志）：

| 对象 / 段名 | 压缩模式 | 航点变化 (丢弃) | 最大关节 `L2` 偏差 (rad) | 最大 TCP 偏差 (mm) | 最大姿态偏差 (°) | 独立几何裁决 (稠密→下发) | 最小臂静障净空变化 (mm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 旧 18C `1v:0030` 预抓 | 两段折线 (`transit, pregrasp`) | `61 → 3` (`-58`) | `0.005217` | `1.9482` | `0.3351` | `True → True` | `18.354 → 18.354` (目标 `43.869→42.503`) |
| 旧 18C `1v:0035` 预抓 | 两段折线 | `61 → 3` (`-58`) | `0.001174` | `0.5959` | `0.0867` | `True → True` | `33.897 → 33.897` (目标 `33.151→32.220`) |
| 旧 18C `2v:0025` 预抓 | 两段折线 | `61 → 3` (`-58`) | `0.005832` | `1.3955` | `0.3005` | `True → True` | `9.189 → 9.189` (目标 `45.859→45.164`) |
| 旧 18C `2v:0037` 预抓 | 两段折线 | `61 → 3` (`-58`) | `0.000603` | `0.3575` | `0.0478` | `True → True` | `44.080 → 44.080` (目标 `31.175→30.653`) |
| 新 20B `1v:0030` 5段 | 预抓2段/抽出降采样/余单段 | `58→3, 39→2, 39→2, 58→14, 39→2` | `0.002922–0.005669` | `0.6368–3.0587` | `0.0662–0.3624` | 微抬/抽出仍 **`False→False`** | 进指 `17.421→17.173`, 微抬 `-3.504→-3.504` |
| 新 20B `1v:0035` 5段 | 预抓2段/抽出降采样/余单段 | `58→3, 20→2, 39→2, 58→15, 39→2` | `0.000528–0.005032` | `0.1690–1.3834` | `0.0115–0.1396` | 全段 `True → True` | 进指 `33.085→32.732`, 微抬/抽出 `9.491→9.491` |
| 新 20B `2v:0025` 2段 | 预抓2段/进指单段 | `58→3, 39→2` | `0.003334–0.006289` | `0.6354–1.4909` | `0.0672–0.3212` | 可达2段 `True → True` | 进指 `8.165→7.918` |
| 新 20B `2v:0037` 5段 | 预抓2段/抽出降采样/余单段 | `58→3, 39→2, 39→2, 39→11, 39→2` | `0.000667–0.005214` | `0.1801–1.2639` | `0.0180–0.1576` | 全段 `True → True` | 全段净空保持 `32.733–97.444` |
| **合成反例 (`test_04`)** | 绕障弯弧经两段压缩 | `21 → 3` (`-18`) | 丢弃抬肘绕障中间点 | — | — | **`True → False`（裁决翻转！）** | 稠密绕过障碍；压缩折线硬穿透合成障碍 |

### 4. CPU 定向反例单元测试结果

`python3 -O -B -m unittest -v tests/perception/test_exp20_full_grasp_chain.py`：**5/5 PASSED**（`16.1 s`），覆盖：
1. 零仿真真值绑定校验 + 错误前沿（`0.80 m`）拒绝 + 错误模式（`shelf_horizontal`）拒绝且不回退 `vertical` + 非法翻转拒绝；
2. 错地图哈希、错地图坐标系（`other_camera`）、段首尾不连续、目标同时作为障碍和持物拒绝；
3. 缺失 `shelf_extract` 拒绝完整计划 + 未裁剪持物穿底板拒绝；
4. 合成绕障路径经 `to_trajectory_plan_compatible()` 丢失中间点后由无碰反转为硬穿透（`dense_geom_ok=True -> dispatched_geom_ok=False`，`waypoints_lost=18`）；
5. 非空归档目录防覆盖拒绝 + 4 条旧 18C 预抓轨迹完整核验回归。

## 复现命令与原始证据

- 完整复现命令：[COMMAND.md](../../../../launch/experiments/exp20_full_grasp_chain/COMMAND.md)
- 新增实验脚本与测试（公共源码零修改）：
  - [exp20a_inputs_and_errata.py](../../../../launch/experiments/exp20_full_grasp_chain/exp20a_inputs_and_errata.py)
  - [worker_20b_curobo_full_plan.py](../../../../launch/experiments/exp20_full_grasp_chain/worker_20b_curobo_full_plan.py)
  - [exp20c_verify_and_exec_compare.py](../../../../launch/experiments/exp20_full_grasp_chain/exp20c_verify_and_exec_compare.py)
  - [run_exp20_full_chain.py](../../../../launch/experiments/exp20_full_grasp_chain/run_exp20_full_chain.py)
  - [test_exp20_full_grasp_chain.py](../../../../tests/perception/test_exp20_full_grasp_chain.py)
- 冻结实验归档目录：`generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain/`
  - 输入勘误与对账：[20a/input_diff_manifest.json](../../../../generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain/20a/input_diff_manifest.json)、[20a/20a_binding_and_reconciliation.json](../../../../generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain/20a/20a_binding_and_reconciliation.json)
  - 20B 规划报告、原始日志与 8 份独立轨迹/开度 `.npz`：[20b/20b_full_plan_report.json](../../../../generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain/20b/20b_full_plan_report.json)、[logs/20b_curobo_full_plan.log](../../../../generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain/logs/20b_curobo_full_plan.log)（`20b/plans/exp20b__*.npz` 共 8 份）
  - 20C 独立审计与执行路径对照：[20c/20c_independent_audit_report.json](../../../../generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain/20c/20c_independent_audit_report.json)
  - 侧视图与 8×7 阶段矩阵可视化：[viz/exp20_shelf_side_view_and_stage_matrix.png](../../../../generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain/viz/exp20_shelf_side_view_and_stage_matrix.png)
  - 输入/源码哈希与输出校验清单：[input_manifest.json](../../../../generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain/input_manifest.json)、[output_manifest.json](../../../../generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain/output_manifest.json)、[manifest.sha256](../../../../generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain/manifest.sha256)

## 复核状态与遗留问题

- **状态**：**待复核**（等待 Codex 独立技术复核；本轮到此停止，未启动 `exp21`）。
- **进入 `exp21`（公共接口修补与受控在线完整抓取仿真）前的最小必做条件**：
  1. **执行器与核验路径对齐（最高优先）**：在 `execute_grasp_6dof` 或新增薄执行入口中直接消费预核验后的完整稠密 `segments` 航点序列；若确需降采样，须先降采样、再对实际下发折线重新独立核验并校验 `trajectory_sha256`，严禁将稠密路径的通过标志继承给压缩折线。
  2. **货架模式硬门禁与预开度纳管**：公共配置统一使用 `shelf_front_edge_x = 0.90 m` 与 `retract_mode = "shelf_extract"`，对未知模式直接报错拒绝（封死静默回退 `vertical`），并将 `88 mm -> pregrasp` 预开度段纳入公共核验与执行前门禁。
  3. **公共安全核验器与规划端补全**：将 `exp19D` 固定底盘 6 形状外部静障与自碰分离、`exp20C` 未裁剪持物全段独立核验合入公共模块；明确后续规划端是否接入真实 B2 ESDF（解决当前 GPU 盒体规划与 B2 独立核验分轨及 `0037` 抽出段 `swept_envelope_risk = 1`）；以及制定应对腕部盲区、后臂/底盘图外传感缺口与真实物理接触/滑移/2 s 持物验证的受控仿真准入策略。
