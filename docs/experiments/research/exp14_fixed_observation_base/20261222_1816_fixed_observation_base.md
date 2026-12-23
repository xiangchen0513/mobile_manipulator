# exp14 固定双视观测下原位搜索与换站规划小样本对照

2026-12-22 · research · exp14_fixed_observation_base · Q4 · Q7 · 小样本探索 · 待复核

## 结论与边界

- **核心结论（仅针对本次两幕四组固定双视观测离线规划机会，预算 ≤ 16 次完整规划）**：
  1. **本轮四组均未观察到“换站规划（策略 B）相比原位多抓法搜索（策略 A）新增可行取出候选”的证据。**
  2. **先改抓法（及候选排序/朝向约束）的三组**：
     - **`C06 + offcenter_analytical`**：前筛全部淘汰（`2 → 0`），最早瓶颈为 Stage 2 L1 夹宽超限（`80.766 mm > 80.0 mm`），且附加诊断显示进近双指亦碰目标（`68/7` 点），**无从比较站位**。
     - **`C10 + offcenter_analytical`**：前筛全部淘汰（`18 → 0`），最早瓶颈为 Stage 2 在线闭合邻物碰撞（`col:closing_hits_obstacle` 占 `18/18`），**无从比较站位**。
     - **`C10 + edgegrasp_std` 缓存**：虽有 `40` 条通过前筛，但前 `16` 名中 `0` 条为前向斜抓（`13/16` 为 `approach_x < 0` 货架背面朝向，另 `3/16` 为 `approach_z ≤ -0.991` 近垂直顶抓），导致策略 A（`b0` 前 16）与策略 B（前 4 × `b0..b3`）均 **`0/16` 可行（全败于 `L2_ik`）**。瓶颈在货架可达朝向候选生成/排序，小幅换站无法解出。
  3. **唯一产生可行解的可比组（`C06 + edgegrasp_std` 缓存，113 条合格）不支持盲目压缩原位抓法预算去换站**：
     - 共同调用与满预算均为 `16` 次：策略 A 在 `b0` 找到 **`2` 个不同可行候选**（第 `1` 次 `edgegrasp_std_0000` 最小净空 `36.924 mm` / 关节余量 `7.531°`，第 `7` 次 `edgegrasp_std_0006` 最小净空 `20.737 mm` / 关节余量 `12.945°`），总规划耗时 `599.652 ms`。
     - 策略 B 找到 `3` 个可行 `(候选, 站位)` 对，但**全部来自同 1 个候选 `edgegrasp_std_0000` 且同一翻转 `flip=True`**（`b0/b2/b3` 共同可行，`b1/b2/b3` 均**零新增可行候选**），总规划耗时 `1104.871 ms`（约 1.84×）。
     - 换站同时暴露 **Q7 退化与不完全改善反例**：侧移 `b1`（`y ≈ +0.140 m`）反而**丢失**原位可行解 `edgegrasp_std_0000`（`PASS → L2_ik`）；前移偏航 `b3` 使 `edgegrasp_std_0000` 关节余量提升 `+3.232°`（`7.531° → 10.763°`）但最小外部净空微降 `-1.732 mm`（`36.924 → 35.192 mm`），并使 `edgegrasp_std_0001` 从 `L2_ik` 推进到 IK 有解（余量 `39.405°`），但仍在 `L3_transit_pregrasp` 撞击货架顶板（`xarm_link5` vs `/World/Scene/Shelf/Ceiling`，`-29.609 mm`）。
  4. **关于“哪些场景值得试换位”的当前边界判断**：本次 `C06/C10` 固定双视小样本中**暂无**可凭换站直接新增可行解的场景；仅在原位已有抓法但需权衡关节余量（如 `C06` `edgegrasp_std_0000` 在 `b3` 余量 `+3.23°`）时看到微弱构型变化，且该改善不及在原位 `b0` 继续搜索到第 `7` 个候选 `edgegrasp_std_0006`（余量 `12.945°`，无需移底盘）。后续若验证换位在“无原位解”场景的价值，需先确保候选池包含前向货架可达抓法（解决 Q4 上游瓶颈）再测。
- **严格适用边界与未测项**：
  - 本报告**仅解释纯 CPU 离线规划机会**，不宣称底盘可连续无碰驶达 `b1..b3`、移动更快、物理抓取成功或总体成功率提升；全部物理执行字段留空（`physical_executed = null`，`physical_success = null`）。
  - **未知空间限制**：四站共用 `obs_replay_v1` 双视融合，不采新图；`C06` 局部未知区占比 `55.48%`、`C10` 为 `58.81%`，未知体素未在 `online_validator` 中作为碰撞障碍。
  - **起始构型与底盘可达性限制**：四站共用固定收臂初姿 `q_start_canon`，未建观测末态到换站后的连续过渡；`b1..b3` 仅核对终点相对静态货架与双视观测障碍的 OBB 净空（≥ `253.57 mm`），未验地面通行路径、视野外地面障碍、打滑与行驶耗时。
  - **未测项**：物理抓取与滑脱、邻物扰动、多步无效往返、长尾任务耗时、真实非 Oracle 分割与定位噪声。

## 问题、对照与判据

关联[任务书](../../../handoffs/2026-12/20261222_1805_gemini_fixed_observation_base.md)、[exp12/13 独立评审](../../../reviews/2026-12/20261222_1652_exp12_exp13_independent.md)及[早期搜索预算勘误](../../platform/exp04_rack_dev/20261217_search_vs_base_move_errata_report.md)，回答 **Q4**（候选与前筛瓶颈）与 **Q7**（固定观测下换站相对原位多搜索是否改善或退化）：

1. **先做同口径原站校验**：在 `obs_replay_v1` 双视原站 `b0` 跑预算 `16` 的 `C02` 解析与 `C08` EdgeGrasp 缓存，严格核对合格可行数与 13B/C 参考值 `8`、`1` 一致，且与公共 `evaluate_proposals_four_stages` 逐项相等后才进入主测；不调参对齐。
2. **固定观测与固定抓法**：每组仅融合、生成、完整前筛一次，保持原始 `raw_quality_score` 降序稳定排序；记录生成、适配、L1（夹宽 `≤ 80 mm` / 预开口 / 指尖高度）、在线掌部、进指与闭合各级漏斗及首个拒因。前筛后 `0` 条合格则中止该组，标为“无从比较站位”。
3. **预先固定两种预算分配（上限 16 次，不补齐、不按结果选站或换序）**：
   - **策略 A（原位多搜索）**：在 `b0` 顺序试前 `min(16, M)` 个合格候选。
   - **策略 B（候选优先换站）**：按候选优先顺序，对前 `min(4, M)` 个合格候选依次试 `b0, b1, b2, b3`（共 `4 × min(4, M) ≤ 16` 次）。
   - 两组严格共享同一 `(pre_rank, base)` 规划调用结果（每组唯一调用 ≤ `28` 次）；一次调用使用该候选经前筛保留的 `effective_allowed_flips`（`GraspPlanner6D.plan` 内部遍历全部允许翻转不跨翻转早停），记录实际尝试翻转、选中翻转、各段 OBB 净空、关节余量与规划耗时。
4. **合格判据（沿用[13B/C 审计脚本](../../../../launch/experiments/exp13_refactor_regression/run_13bc_gating_and_store_audit.py)）**：须同时满足 Stage 2 前筛通过、`self_grasp_planner_6d` 规划 `valid=True`、选中翻转在允许集合内、预抓/进近/闭合扫掠/持物抽出四项 OBB 校验无失败且 `held_object_checked=True`。

## 配置、版本、数据划分与预算

- **代码版本与现场**：分支 `research/active-view-ppo`，`HEAD = 76b410c`（只读核查，工作区含 224 条未提交重构及新实验条目，未做 Git 写操作；未改公共模块、核心算法、资产与根文档）。环境为纯 CPU 离线（Python `3.10.12`，NumPy `1.21.5`，SciPy `1.8.0`，`OPENBLAS_NUM_THREADS=1`，零 Isaac/GPU）。
- **输入来源与核对**：
  - 双视观测：`generated/experiments/exp04_batch1_diag/obs_replay_v1/` 下 `C02_shelf_simple_box`、`C08_shelf_mug_handle_back`、`C06_shelf_mug_handle_side`、`C10_shelf_pudding_corridor_neighbor`，均验证 `n_views=2`、`views_used=['SV_front_mid', 'SV_left_oblique']`、`depth_unit='m'`、`camera_frame_convention='ros_optical_x_right_y_down_z_forward'`、`mask_source='oracle_instance_seg_controlled'`、`online_validator.has_dynamic_scene_gt_shapes() == False`。`C06` 无动态观测障碍簇；`C10` 含 1 个观测障碍簇 `/Observed/Obstacle_cluster_0`（AABB `[0.9962, -0.1040, 0.5000] .. [1.0566, -0.0387, 0.6143]`）。
  - 缓存抓法：`generated/experiments/exp06_batch3/edgegrasp/edgegrasp_std_raw_proposals.json`（SHA-256 `4d0b0aad...4efb16`），`method='edgegrasp_std'`、`version='edgegrasp_std_ckpt180'`、`n_views=2`，每幕 `150` 条世界系（`m`）`edgegrasp_panda` 原始候选。已核实 `case_id`、`n_views`、`method` 及 `base_pose_w` 与对应 `obs_replay_v1` 误差均为 `0.0 m / 0.0 rad`；实时 `GripperFrameAdapter` 与缓存内历史 `adapted_grasp` 抓取中心最大差 `≤ 0.0132 mm`、夹宽差 `0.0 mm`。**旧缓存缺失且无法独立核实的字段**如实标注为：`view_names_order_absent_in_legacy_cache`、`entry_level_frame_id_inferred_from_proposal_schema`、`entry_level_units_inferred_from_proposal_schema`。
  - 规划器与参数：`self_grasp_planner_6d`（`early_exit=True`，`rm4d=None`，`use_method_raw_score_order=True`，`enable_online_gripper_target_check=True`，`require_held_object_check=True`，`check_closing_sweep=True`，夹宽上限 `80.0 mm`，外部净空阈值 `pregrasp 5 mm / approach 3 mm / extract 3 mm`），持物代理均为在线 `est_geometry`。
- **SE(2) 假设站位构造与静态边界核对**：仅从 `generated/experiments/exp06_batch3/multibase_replay_v1/` 对应幕读取 `v0..v3` 的 `base_pose_w`（未读取或融合任何 multibase 图像/深度/掩膜；核实两套回放的 `q_start_canon` 与 37 个静态货架碰撞体完全一致；`.npz` 与 `online_meta.json` 站位舍入差 `≤ 4.65e-7`），按 $b_i = b_0 \times v_0^{-1} \times v_i$ 构造（右手世界系 +X 朝货架前沿 `0.90 m`、+Y 向左、yaw 绕 +Z 逆时针；SE(2) 逆核验误差 `≤ 2.22e-16`；全部规划调用经 `_world_to_arm` 回投世界系最大误差 `< 1e-12 m / < 1e-10°`）：

| 场景 | 站位 | 来源视角名 | 相对 `v0` `(Δx, Δy m, Δyaw°)` | 构造站位 `b_i = (x, y m, yaw rad / deg)` | 车体 `x_max` (m) | 底盘静态最小净空 (mm) | `q_start` 臂静态净空 (mm) |
|---|---|---|---|---|---:|---:|---:|
| C06 | `b0` | `v0_base_ref` | `(0.0000, 0.0000, 0.000°)` | `(0.279986, -0.000288, -0.001998 / -0.114°)` | `0.5873` | `312.72` | `368.23` |
| C06 | `b1` | `v1_base_trans_y140` | `(-0.0001, +0.1401, +0.097°)` | `(0.280166, +0.139851, -0.000312 / -0.018°)` | `0.5874` | `312.65` | `368.12` |
| C06 | `b2` | `v2_base_yaw_m16deg` | `(+0.0002, -0.0000, -16.062°)` | `(0.280185, -0.000335, -0.282339 / -16.177°)` | `0.6039` | `302.77` | `366.79` |
| C06 | `b3` | `v3_base_trans_yaw` | `(+0.0501, -0.1199, +14.054°)` | `(0.329824, -0.120332, +0.243292 / +13.940°)` | `0.6464` | `253.58` | `313.89` |
| C10 | `b0` | `v0_base_ref` | `(0.0000, 0.0000, 0.000°)` | `(0.279982, -0.000283, -0.001991 / -0.114°)` | `0.5873` | `312.73` | `368.23` |
| C10 | `b1` | `v1_base_trans_y140` | `(-0.0001, +0.1401, +0.092°)` | `(0.280131, +0.139834, -0.000393 / -0.023°)` | `0.5873` | `312.68` | `368.15` |
| C10 | `b2` | `v2_base_yaw_m16deg` | `(+0.0001, -0.0000, -16.065°)` | `(0.280092, -0.000284, -0.282381 / -16.179°)` | `0.6038` | `302.77` | `366.88` |
| C10 | `b3` | `v3_base_trans_yaw` | `(+0.0501, -0.1199, +14.055°)` | `(0.329835, -0.120317, +0.243317 / +13.941°)` | `0.6464` | `253.57` | `313.88` |

## 样本、分母、结果与异常

### 1. 原站 `b0` 校验对照（预算 16，与官方 `evaluate_proposals_four_stages` 逐项一致）

| 校验组 | 生成 / 适配 / L1 / 掌部 / 进指 / 闭合(合格) | 送规 | 合格可行数（参考） | 首解序号与 ID | 首解净空 / 余量 | 规划耗时 (ms) | 物理执行 |
|---|---|---:|---:|---|---|---:|---|
| `cal_C02_2v_offcenter` | `38 / 38 / 38 / 38 / 38 / 38` | `16` | **`8`** (`8`) | `#1 off_0130` (`flip=F`) | `24.393 mm / 28.640°` | `1994.264` | 未测 (`null`) |
| `cal_C08_2v_edgegrasp_cached` | `150 / 150 / 150 / 145 / 122 / 122` | `16` | **`1`** (`1`) | `#3 edgegrasp_std_0002` (`flip=T`) | `34.236 mm / 15.351°` | `546.820` | 未测 (`null`) |

- 失败分布：`C02` 其余 `8/16` 均败于 `L2_ik`；`C08` 前筛拒因 `col:palm_hits_target=5`、`col:finger_early_hit_target=23`，送规其余 `15/16` 均败于 `L2_ik`。两项与参考值精确吻合。

### 2. 主测四组 Stage 1–2 固定前筛漏斗（逐级串联计数与首个拒因）

| 主测组 | 生成 | 适配 | L1 夹宽 | L1 开口 | L1 全过 | 掌部 | 进指 | 闭合(前筛通过) | 首个拒因明细 | 可比状态与最早瓶颈 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `C06_2v_offcenter` | `2` | `2` | **`0`** | `0` | `0` | `0` | `0` | **`0`** | `L1:grasp_width_80.8mm_exceeds_80mm: 2` | **停测（无从比较站位）**：L1 超宽（`80.766 mm`） |
| `C06_2v_edgegrasp_cached` | `150` | `150` | `150` | `150` | `150` | `144` | `113` | **`113`** | `col:palm_hits_target: 6`, `col:finger_early_hit_target: 31` | **进入站位对照**（唯一调用 `28` 次） |
| `C10_2v_offcenter` | `18` | `18` | `18` | `18` | `18` | `18` | `18` | **`0`** | `col:closing_hits_obstacle: 18` | **停测（无从比较站位）**：闭合扫掠碰邻物 |
| `C10_2v_edgegrasp_cached` | `150` | `150` | `150` | `150` | `147` | `142` | `103` | **`40`** | `L1:fingertip_z: 3` (`0.503m×2, 0.506m×1`), `palm: 5`, `finger: 39`, `closing_obs: 63` | **进入站位对照**（唯一调用 `28` 次） |

注：`C06_2v_offcenter` 两条超宽候选（`ctr_0001`、`ctr_0002`）的附加在线碰撞诊断亦显示 `finger_approach_target_hits = 68 / 7`（`finger_approach_ok = False`），但首个拦截闸门为 L1 夹宽超限；`C10_2v_offcenter` 全部 18 条 `palm/finger` 均通过，闭合邻物命中 `78..83+` 点。

### 3. 可比组策略 A vs 策略 B 对比（实际次数 = 共同调用次数 = 满预算 = `16`，无补齐）

| 组别 | 策略 | 调用次数 | 是否有解 | 首解序号 (ID / 站位 / 翻转) | 可行调用数 | 不同可行候选数 (ID) | 最佳外部净空 (mm) | 最佳关节余量 (°) | 总规划耗时 (ms) | 失败阶段统计 | 物理结果 |
|---|---|---:|---|---|---:|---|---:|---:|---:|---|---|
| `C06_2v_edgegrasp_cached` | **A（`b0` 前 16）** | `16` | **是** | `#1` (`edgegrasp_std_0000` / `b0` / `T`) | `2` | **`2`** (`_0000`, `_0006`) | `36.924` | **`12.945`** | **`599.652`** | `L2_ik: 14` | 未测 |
| `C06_2v_edgegrasp_cached` | **B（前 4 × `b0..b3`）** | `16` | **是** | `#1` (`edgegrasp_std_0000` / `b0` / `T`) | `3` | **`1`** (`_0000` ×3 站) | `36.964` | `10.763` | `1104.871` | `L2_ik: 12`, `L3_transit_pregrasp: 1` | 未测 |
| `C10_2v_edgegrasp_cached` | **A（`b0` 前 16）** | `16` | **否** | `None` | `0` | `0` (`[]`) | `None` | `None` | `4.545` | `L2_ik: 16` | 未测 |
| `C10_2v_edgegrasp_cached` | **B（前 4 × `b0..b3`）** | `16` | **否** | `None` | `0` | `0` (`[]`) | `None` | `None` | `61.149` | `L2_ik: 16` | 未测 |

### 4. 前 4 个合格候选的原位 `b0` 与各新站逐一配对表

| 组别 | 配对 | 新增可行 ID | 丢失可行 ID | 共同可行（同抓姿同翻转） | 共同可行（仅换翻转） | 双方不可行 ID | 关键指标 / 阶段变化 |
|---|---|---|---|---|---|---|---|
| `C06_eg` | `b0 vs b1` | `[]` | **`['edgegrasp_std_0000']`** | `[]` | `[]` | `_0001, _0002, _0003` | `_0000` 由 `PASS (flip=T)` 退化为 `L2_ik` |
| `C06_eg` | `b0 vs b2` | `[]` | `[]` | `['edgegrasp_std_0000']` (`T→T`) | `[]` | `_0001, _0002, _0003` | `_0000` 净空 `+0.040 mm`、余量 `+0.625°` |
| `C06_eg` | `b0 vs b3` | `[]` | `[]` | `['edgegrasp_std_0000']` (`T→T`) | `[]` | `_0001, _0002, _0003` | `_0000` 净空 `-1.732 mm`、余量 `+3.232°`；`_0001` 由 `L2_ik` 变为 `L3_transit_pregrasp` |
| `C10_eg` | `b0 vs b1/b2/b3` | `[]` | `[]` | `[]` | `[]` | `_0001, _0003, _0005, _0008` | 四站全部 `L2_ik`，无任何可行解或阶段跃迁 |

### 5. 具体差异原始记录举证（摘自 `exp14_candidates_and_plans.json`）

1. **`C06_2v_edgegrasp_cached` · `edgegrasp_std_0000`（`pre_rank=1`, `score=0.97102`, 宽 `35.46 mm`, `app=[+0.77464, +0.40058, -0.48936]`, `allowed_flips=[False, True]`）**：
   - `b0`：`eligible=True`，`flip=True`，`margin=7.531°`，`tcp_err=(1.582 mm, 0.225°)`，四段净空 `pre=49.813 / l4_agg=36.924 / closing=36.924 / extract=39.505 mm`（总最小 `36.924 mm`），耗时 `189.437 ms`。
   - `b1`（`y=+0.139851 m`）：**丢失可行解**，`eligible=False`，`ik_feasible=False`，`failure_stage='L2_ik'`（`ik_no_comfort_solution`），耗时 `47.009 ms`。
   - `b2`（`yaw=-16.177°`）：同翻转通过，`margin=8.156°`，`pre=49.800 / closing=36.964 / extract=39.656 mm`（总最小 `36.964 mm`），耗时 `191.858 ms`。
   - `b3`（`x=0.329824, y=-0.120332, yaw=+13.940°`）：同翻转通过，`margin=10.763°`，`pre=49.607 / closing=35.192 / extract=39.432 mm`（总最小 `35.192 mm`），耗时 `173.168 ms`。
2. **`C06_2v_edgegrasp_cached` · `edgegrasp_std_0001`（`pre_rank=2`, `score=0.97068`, `app=[+0.52894, +0.30778, -0.79088]`）**：
   - `b0 / b1 / b2`：均 `ik_feasible=False`（`L2_ik`）。
   - `b3`：换站解锁了 IK（`ik_feasible=True`，`flip=True`，`margin=39.405°`，`tcp_err=(2.474 mm, 0.095°)`），但因俯仰偏陡在 `L3_transit_pregrasp` 撞击货架顶板：`pregrasp_external_collision_risk(-29.6mm:('/World/Robot/xarm_link5/collisions', '/World/Scene/Shelf/Ceiling/geometry/mesh'))`，耗时 `115.399 ms`，仍不可提交。
3. **`C06_2v_edgegrasp_cached` · `edgegrasp_std_0006`（`pre_rank=7`, `score=0.93447`, `app=[+0.70698, +0.43699, -0.55613]`）**：
   - 仅策略 A 在原站 `b0` 第 `7` 次调用触达（策略 B 因预算分给前 4 候选的四站位未覆盖）：`eligible=True`，`flip=True`，`margin=12.945°`，`pre=27.553 / closing=40.410 / extract=20.737 mm`（总最小 `20.737 mm`），耗时 `189.622 ms`。
4. **`C10_2v_edgegrasp_cached`（无差异原因记录）**：
   - 前 `4` 名（`edgegrasp_std_0001 / 0003 / 0005 / 0008`）全部宽 `80.0 mm`，其中前 3 条 `app_z ∈ [-0.997, -0.992]` 近垂直顶抓、第 4 条 `app_x = -0.517` 背面朝向；`b0..b3` 共 16 次及 `b0` 第 5–16 名（12 条中有 11 条 `app_x < 0`、1 条 `app_z = -0.995`）全部在 `L2_ik` 淘汰（仅 `_0003` 在 `b3` 因多轮种子求解耗时 `56.497 ms`，其余均 `< 1 ms`）。

## 复现命令与原始证据

- **实验脚本**：[run_exp14_fixed_observation_base.py](../../../../launch/experiments/exp14_fixed_observation_base/run_exp14_fixed_observation_base.py)
- **命令说明**：[COMMAND.md](../../../../launch/experiments/exp14_fixed_observation_base/COMMAND.md)
- **本机原始产物目录**：`generated/experiments/exp14_fixed_observation_base/20261222_181525_fixed_obs_base/`
  - `exp14_config_and_inputs.json`（环境版本、只读 Git 现场、输入哈希、旧缓存缺失字段清单、SE(2) 站位构造与静态边界净空、显式限制声明）
  - `exp14_candidates_and_plans.json`（全部 6 组逐候选 Stage 1–2 明细、两策略固定序列、全部唯一 `(候选, 站位)` 规划调用记录、翻转/净空/耗时与世界回投精度）
  - `exp14_summary.json`（由明细复算并与官方四阶段接口交叉核验后的校验表、前筛漏斗、策略 A/B 对比表与前 4 站位配对表）
  - `run.log`（完整终端运行日志）
  - `manifest.sha256`（本轮原始产物、脚本、命令与报告校验清单）

## 复核状态与遗留问题

- **复核状态**：**待 Codex 独立复核**（执行方自检：C02=8 / C08=1 口径校验通过，全部 6 组与 `evaluate_proposals_four_stages` 逐项一致，SE(2) 与世界回投误差 `< 1e-12`，未改公共代码与根文档）。
- **本轮发现与遗留问题**：
  1. `offcenter_analytical` 在 `C06`（宽 `80.8 mm` 刚超 80 mm 上限且进指碰目标）与 `C10`（18/18 闭合碰邻物）均在前筛清零，无法直接支持这两类受限场景的站位规划对比。
  2. `edgegrasp_std` 原始评分排序未引入货架朝向先验，在 `C10` 走廊邻物场景下前 16 名合格候选完全被背面朝向（`13/16`）与垂直顶抓（`3/16`）占据，导致 16 次预算内无论原位还是小幅换站均 `0` 解。
  3. 本轮为两幕小样本固定观测探索，且未开启新站位补观与物理执行；若后续研究 Q4/Q7，建议先在 `C06/C10` 解决前向货架可达抓法生成或排序，再在更大场景集上对照“原位搜索 vs 换站规划 vs 换站并补观”。
