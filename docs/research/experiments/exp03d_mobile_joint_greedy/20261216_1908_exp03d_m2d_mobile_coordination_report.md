# M2D（Exp03D）连续物理底盘运动、五组传统基线公平评测与同初态多动作顺序诊断报告

> 生成时间：2026-12-16 19:08（**历史初版存档**；经 Codex 独立复核发现 `or 1.0` 与 `B5` 选抓接口问题后，正式同版本修复数据与公平对照请以 **[M2D.5 阶段复核报告](file:///home/xiangchen/isaac/projects/mobile_manipulator/docs/research/experiments/exp03d_mobile_joint_greedy/20261217_exp03d_m2d5_stage_review_report.md)** 为准；本文仅保留作开发历史记录，并已更正下表 3.1 中 `B4/B5` 平均位移与臂运动量转抄误差及删除提前推论。）  
> 分支：`research/active-view-ppo`（基于 M2C 提交 `e8eaabd`，暂未启动 RL 训练）  
> 核心目标：验证受限货架下移动底盘参与的必要性、多步协同决策相对固定规则与单步贪心的真实研究收益，并同步审视第三章探索性物理样本分布与底层麦轮建模假设。

---

## 1. 阶段交付清单与架构闭环

本阶段严格遵循既定研究边界（仿真为主、理想局部 `task_frame` 相对位姿 `IdealSimBasePoseProvider`、零定位噪声/零 ICP、全程通过冻结 Common Action `[vx, vy, wz]` 驱动真实 PhysX、在线规划零动态真值泄漏、特征严格机器人相对表达）：

1. **连续物理底盘运动与驻车保持**：[mobile_base_nav.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/control/mobile_base_nav.py)
   - `validate_base_pose_and_path`：使用真实 USD 校验器对 `(x, y, yaw)` 连续插值轨迹（含轮组、MID360 与收纳机械臂 `q_home`）做全路径外部净空筛查（`≥ 18 mm`）；
   - `move_base_continuous`：120 Hz 闭环跟踪 `task_frame` 相对位姿，支持前后（`vx`）、横移（`vy`）与偏航旋转（`wz`）任意组合，带加速度平滑限幅与实时接触安全停机；
   - `compute_base_hold_velocity_body`：机械臂作业期间通过冻结 Common Action `[vx, vy, wz]` 抵消无摩擦轮面因臂体反作用引起的滑动，将作业期底盘漂移从 `15–32 mm` 压制至 **`< 1 mm`**（详见独立建模分析：[20261216_mecanum_base_modeling_analysis.md](file:///home/xiangchen/isaac/projects/mobile_manipulator/docs/research/experiments/exp03d_mobile_joint_greedy/20261216_mecanum_base_modeling_analysis.md)）。
2. **共享动态候选动作空间引擎（直通未来 Ch.4 Masked PPO）**：[mobile_active_actions.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/tasks/mobile_active_actions.py)
   - 统一生成 $A_t = A_t^{\text{view}} \cup A_t^{\text{base}} \cup A_t^{\text{grasp}}$，全部候选均采用机器人本体相对坐标与在线白名单特征；
   - **移后自适应安全腕部视点求解**：基于 URDF 精确 `T_link6_optical` 外参，在任意底盘位姿 `(x, y, yaw)` 下求解面向目标/货架内部的安全 Look-At IK，并以 `32×24` 观测障碍粗深度 Z-Buffer 计算遮挡感知预期信息增益；
   - **抓取点×抽出终点联合 RM4D 底盘选位**：以 $\sqrt{\text{RM4D}(\mathbf{p}_{\text{grasp}}) \cdot \text{RM4D}(\mathbf{p}_{\text{extract}})}$ 联合评估进深可达性与向后抽出净空，消除纯单点 RM4D 过近站位导致的抽出自碰。
3. **五组公平传统基线与多动作顺序运行器**：[mobile_baselines.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/tasks/mobile_baselines.py)
   - 共享完全一致的感知、融合、全自由度 6-DoF 抓取规划、连续底盘控制与真实 PhysX 抽出检验后端，绝不人为削弱任何基线自由度。
4. **M2D 基准场景与独立预留未见布局**：[shelf_scenarios.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/tasks/shelf_scenarios.py)
   - 保持 M2C 原始 `S1–S7` 10 场景定义完全不变，新增 `build_m2d_benchmark_scenarios()`（`exp03c_shelf35` 11 场景 + `exp03c_shelf30` 2 场景）；
   - 新增 4 组独立未见布局 `build_m2d_heldout_unseen_scenarios()`（`H1–H4`，全部经纯 CPU 离线验证 `N_fixed=0, N_mobile≥1`），**本阶段严格零接触、不参与任何调参**，预留作 M3/M4 未见泛化评测。
5. **GUI 可视化人工演示入口**：[run_exp03d_gui_demo.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/launch/experiments/exp03d_mobile_joint_greedy/run_exp03d_gui_demo.py)
   ```bash
   /home/xiangchen/miniconda3/envs/env_isaaclab/bin/python \
     launch/experiments/exp03d_mobile_joint_greedy/run_exp03d_gui_demo.py \
     --scenario S6_sidewall_view_grasp_conflict --policy B5_Joint_Greedy
   ```
   （默认开启 Isaac Sim GUI，舒适 3/4 侧俯视角，支持 `--scenario S3a / S5 / S6 / M1 / M2 / M4 / all` 及任意 `--policy`。）

---

## 2. M2D-1 连续物理底盘运动与 S3 / S5 / S6 完整闭环验证

原始输出：
- 35 cm 主货架（驻车保持修正前诊断存档）：[20261216_165927_m2d1_verify_exp03c_shelf35/summary.json](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp03d_mobile_joint_greedy/20261216_165927_m2d1_verify_exp03c_shelf35/summary.json)（`3/5` 通过，暴露无摩擦底盘 `15–32 mm` 反作用漂移与后退广角视锥伪增益）
- 35 cm 主货架（修正后正式验证）：[20261216_170843_m2d1_verify_exp03c_shelf35/summary.json](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp03d_mobile_joint_greedy/20261216_170843_m2d1_verify_exp03c_shelf35/summary.json)
- 30 cm 压力货架验证：[20261216_172010_m2d1_verify_exp03c_shelf30/summary.json](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp03d_mobile_joint_greedy/20261216_172010_m2d1_verify_exp03c_shelf30/summary.json)

### 2.1 3-DoF 连续平面底盘运动精度（前后 / 横移 / 旋转）

| 运动科目 | 目标位姿 `(x, y, yaw)` | 到位误差（位置 / 偏航） | 实测位移 / 转角 | 路径最小 USD 净空 | 最大车体倾角 `max_rp` | 碰撞 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `forward_+X` | `(0.50, 0.00, 0°)` | `7.76 mm / 0.00°` | `0.171 m / 0.0°` | `148.3 mm` | `0.00°` | 0 |
| `strafe_left_+Y` | `(0.50, +0.24, 0°)` | `7.90 mm / 0.00°` | `0.233 m / 0.0°` | `148.3 mm` | `0.00°` | 0 |
| `yaw_cw_-18deg` | `(0.46, +0.24, -18°)` | `4.36 mm / 1.48°` | `0.037 m / 16.5°` | `147.9 mm` | `0.00°` | 0 |
| `diag_strafe_yaw_+18deg` | `(0.34, -0.22, +18°)` | `8.05 mm / 0.13°` | `0.474 m / 34.4°` | `182.8 mm` | `0.00°` | 0 |
| `return_backward_-X_0deg` | `(0.22, 0.00, 0°)` | `7.96 mm / 0.26°` | `0.240 m / 17.6°` | `302.7 mm` | `0.00°` | 0 |

### 2.2 S3 / S5 / S6 及 30 cm 压力层完整移动抓取抽出闭环

| 测试用例 | 货架层高 | 策略 | 底盘位姿轨迹 `(x, y, yaw)` | 视点数 / 移底盘 | 抽出结束 / 悬停结束包络净空 | 结果 / 碰撞 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `S3a_advance_closed_loop` | 35 cm | `B5_Joint_Greedy` | `(0.22, 0.00, 0°) → (0.344, 0.000, 0°)` | `2 / 1` | `+35.8 mm / +37.3 mm` | **PASS** / 0 |
| `S5_strafe_yaw_closed_loop` | 35 cm | `O5_MoveThenObs`（含 +10° 偏航） | `(0.32, 0.00, 0°) → (0.322, -0.212, +9.9°)` | `2 / 1` | `+39.1 mm / +40.4 mm` | **PASS** / 0 |
| `S5_autonomous_joint_greedy` | 35 cm | `B5_Joint_Greedy` | `(0.32, 0.00, 0°) → (0.281, -0.062, 0°)` | `1 / 1` | `+40.0 mm / +41.3 mm` | **PASS** / 0 |
| `S6_strafe_yaw_closed_loop` | 35 cm | `O5_MoveThenObs`（含 -10° 偏航） | `(0.32, 0.00, 0°) → (0.322, +0.232, -9.9°)` | `2 / 1` | `+39.1 mm / +39.9 mm` | **PASS** / 0 |
| `S6_autonomous_joint_greedy` | 35 cm | `B5_Joint_Greedy` | `(0.32, 0.00, 0°) → (0.459, +0.233, 0°)` | `2 / 1` | `+40.1 mm / +41.2 mm` | **PASS** / 0 |
| `S3b_shelf30_autonomous` | 30 cm | `B5_Joint_Greedy` | `(0.32, 0.00, 0°)`（无需移动） | `1 / 0` | `+40.8 mm / +42.1 mm` | **PASS** / 0 |
| `M5_shelf30_lateral_autonomous` | 30 cm | `B5_Joint_Greedy` | `(0.32, 0.00, 0°)`（首帧未检出→斜视恢复→6-DoF 侧绕） | `2 / 0` | `+40.9 mm / +42.1 mm` | **PASS** / 0 |
| `M5_shelf30_lateral_yaw` | 30 cm | `O5_MoveThenObs`（含 +10° 偏航） | `(0.32, 0.00, 0°) → (0.322, -0.212, +9.9°)` | `2 / 1` | `+40.4 mm / +42.2 mm` | **PASS** / 0 |

**M2D-1 结论**：35 cm（`5/5`）与 30 cm（`3/3`）货架完整闭环 100% 通关、**0 物理碰撞**，验证了前后/横移/旋转、移后 `task_frame` 地图融合、移后自适应 Look-At 腕部重观察、全自由度抓取规划与严格三维包络抽出全链路。

---

## 3. M2D-2 五组传统基线公平配对评测（55 幕真实 PhysX）

原始输出：
- [summary.json](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp03d_mobile_joint_greedy/20261216_173904_m2d2_baselines_exp03c_shelf35_oracle/summary.json)
- [paired_matrix.csv](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp03d_mobile_joint_greedy/20261216_173904_m2d2_baselines_exp03c_shelf35_oracle/paired_matrix.csv)

评测设置：`exp03c_shelf35`，`OracleSegmenter`（理想 2D 实例掩膜 + 仿真真实深度 + 零动态几何真值在线规划），10 个物理可行场景（4 静止相关 + 6 移动必需）+ 1 个真实不可达负对照 `S7`，共 **55 幕配对 PhysX 执行**。综合动作代价定义：`cost = 1.0*views + 2.0*base_trans_m + 0.7*base_rot_rad + 0.15*arm_travel_rad`。

### 3.1 五组基线汇总对比

| 基线方法 | 全部可行任务 (10) | 静止子集 (4) | 移动子集 (6) | 负对照 `S7` 安全拒止 | 物理碰撞 | 平均视点数 | 平均移底盘 | 平均底盘位移 | 平均臂运动量 | 平均综合代价 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`B1_1V_Direct`**（单视角直抓） | `2/10` (**20.0%**) | `2/4` | `0/6` | `1/1` | **0** | `1.0` | `0.0` | `0.00 m` | `4.11 rad` | `1.62` |
| **`B2_FixedBase_FixedSeq`**（固定底盘定序 3 视） | `3/10` (**30.0%**) | `3/4` | `0/6` | `1/1` | **0** | `3.0` | `0.0` | `0.00 m` | `10.71 rad` | `4.61` |
| **`B3_FixedBase_Adaptive`**（固定底盘自适应观察） | `3/10` (**30.0%**) | `3/4` | `0/6` | `1/1` | **0** | `2.8` | `0.0` | `0.00 m` | `11.57 rad` | `4.54` |
| **`B4_Staged_ObsThenMove`**（先观后移分阶段） | `9/10` (**90.0%**) | `4/4` | `5/6` | `1/1` | **0** | `3.0` | `1.0` | `0.124 m` | `18.10 rad` | `5.96` |
| **`B5_Joint_Greedy`**（同候选联合贪心） | `9/10` (**90.0%**) | `4/4` | `5/6` | `1/1` | **0** | `1.3` | `1.0` | `0.135 m` | `11.09 rad` | **`3.23`** |

### 3.2 逐场景配对结果矩阵

| 场景 | 类别 | `B1` | `B2` | `B3` | `B4` | `B5` | 关键现象 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `S1a_clear_shouldered_bottle` | 静止易解 | PASS (`c2.4`) | PASS (`c5.2`) | PASS (`c5.5`) | PASS (`c5.8`) | PASS (`c2.4`) | `B5` 与 `B1` 同为 1 视 0 移最优解 |
| `S2a_front_occ_shouldered_bottle` | 局部遮挡 | PASS (`c2.6`) | PASS (`c5.8`) | PASS (`c5.6`) | PASS (`c6.3`) | PASS (`c2.6`) | `B5` 避免冗余移动 |
| `S2b_heavy_occ_can_wide_recovery` | 重度遮挡 | FAIL | FAIL | FAIL | PASS (`c6.1`) | PASS (`c2.9`) | 固定底盘被前宽挡板卡死，底盘侧移破局 |
| `S3a_deep30_mobile_advance` | 深层前进 | FAIL | FAIL | FAIL | PASS (`c5.8`) | PASS (`c3.0`) | `N_fixed=0`，连续前移解锁抓取与抽出 |
| `S5_compound_hidden_obstacle` | 隐藏障碍 | FAIL | PASS (`c5.6`) | PASS (`c6.0`) | PASS (`c6.1`) | PASS (`c2.7`) | 主动观察相对单视角直抓实现 `+10 pp` 增益 |
| `S6_sidewall_view_grasp_conflict` | 侧壁冲突 | FAIL (`L0`) | FAIL | FAIL | PASS (`c6.5`) | PASS (`c4.4`) | 首帧 `target_found=False`→不终止→横移找回抽出 |
| **`M1_front_barrier_lateral_pocket`** | **居中宽障** | FAIL (`L0`) | FAIL | FAIL | **PASS (`c6.3`)** | **FAIL (`L0`)** | **`B5` 短视盲目先移向错误 `+Y` 侧耗尽移步；`B4` 先斜视判别左右再移动成功** |
| `M2_deep_lateral_corner_box` | 深角斜盒 | FAIL | FAIL | FAIL | PASS (`c6.1`) | PASS (`c2.9`) | 跨物体（窄高斜置纸盒）移动抓取成功 |
| **`M3_deep_center_cluttered_can`** | **深层夹道** | FAIL | FAIL | FAIL | **FAIL (`no_fea`)** | **PASS (`c4.6`)** | **`B4` 刚性单次移动未进甜区失败；`B5` 两步闭环修正到位成功** |
| `M4_occ_hidden_trap_bottle` | 遮挡陷阱 | FAIL | FAIL | FAIL | PASS (`c6.3`) | PASS (`c2.9`) | 横移绕避隐藏宽罐头成功抽出 |
| `S7_truly_infeasible_buried` | 不可达负对照 | 安全拒止 | 安全拒止 | 安全拒止 | 安全拒止 | 安全拒止 | 全员 0 误抓、0 碰撞 |

**M2D-2 核心科学结论**：
1. **在充分开放机械臂全自由度 6-DoF 抓取能力、未人为削弱固定底盘的前提下**，固定底盘基线在移动受限子集上仅为 `0/6`，总体 `20%–30%`；引入连续物理底盘移动后成功率跃升至 **`90.0%`（`+60.0 pp`，0 碰撞）**，确证了受限货架下底盘参与的刚性必要性。
2. **`B4` 与 `B5` 呈现互补自然失效**：两者的并集上界达 **`10/10 (100%)`**，但单一规则 `B4` 在 `M3` 失败且平均代价高达 `5.96`，单步贪心 `B5` 虽将代价压降 `45.8%`（至 `3.23`）却在 `M1` 因短视盲移失败。

---

## 4. M2D-3 同初态多动作顺序配对诊断与第三章探索性样本审计

原始输出：
- [summary.json](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp03d_mobile_joint_greedy/20261216_182111_m2d3_action_order_exp03c_shelf35_oracle/summary.json)
- [action_order_matrix.csv](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp03d_mobile_joint_greedy/20261216_182111_m2d3_action_order_exp03c_shelf35_oracle/action_order_matrix.csv)

### 4.1 同初态六种动作顺序配对矩阵（36 幕真实 PhysX，全程 0 碰撞）

| 场景 | `O1_Direct` (直抓) | `O2_ObsFirst` (先观) | `O3_MoveFirst` (先移不重观) | `O4_ObsThenMove` (先观→移→重观) | `O5_MoveThenObs` (先移→重观) | `B5_Joint_Greedy` (单步联合贪心) | 本场景最优合理序列 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `S1a_clear_shouldered_bottle` | **PASS (`c2.4`)** | PASS (`c3.9`) | PASS (`c2.8`) | PASS (`c5.8`) | PASS (`c4.3`) | **PASS (`c2.4`)** | **`O1` / `B5`**（免冗余观察与移动） |
| `S3a_deep30_mobile_advance` | FAIL | FAIL | FAIL (`cErr=2.36mm` 边界) | PASS (`c5.8`) | PASS (`c4.7, cErr=0.70mm`) | **PASS (`c3.0`)** | **`B5` / `O5`**（移后重观大幅收敛误差） |
| `S5_compound_hidden_obstacle` | FAIL | PASS (`c4.4`) | PASS (`c2.7`) | PASS (`c6.1`) | PASS (`c4.3`) | **PASS (`c2.7`)** | **`B5` / `O3` / `O2`** |
| `S6_sidewall_view_grasp_conflict` | FAIL (`L0`) | FAIL | FAIL (`L0`, 缺移后重观) | PASS (`c6.5`) | **PASS (`c4.4`)** | **PASS (`c4.4`)** | **`O5` / `B5`**（比 `O4` 省 **`32.8%`** 代价） |
| **`M1_front_barrier_lateral_pocket`** | FAIL (`L0`) | FAIL | FAIL (`L0`) | **PASS (`c6.3`)** | **FAIL (`L0`)** | **FAIL (`L0`)** | **`O4` 唯一通过**（居中遮挡必须先斜视消歧！） |
| `M4_occ_hidden_trap_bottle` | FAIL | FAIL | PASS (`c2.9`) | PASS (`c6.3`) | PASS (`c4.5`) | **PASS (`c2.9`)** | **`B5` / `O3`** |
| **总计（6 场景配对）** | `1/6 (16.7%)`, `c1.55` | `2/6 (33.3%)`, `c3.38` | `3/6 (50.0%)`, `c2.49` | `6/6 (100%)`, `c6.14` | `5/6 (83.3%)`, `c4.29` | `5/6 (83.3%)`, `c3.22` | **无单一固定顺序全局最优** |

**自然场景中的核心多步协同洞见（`S6` vs `M1` + `M3`）**：
- `S6` 与 `M1` 首帧均触发 `target_found=False`，但空间结构有本质差异：
  - `S6` 的挡板偏置在 `+Y` 侧，盲区方向明确，因此**先移后观（`O5` / `B5`）**直接省去坏站位上的多余臂观察，比 `O4` 降低 **`32.8%`** 动作代价；
  - `M1` 的宽挡板居中（`y=-0.02 m`），左右两侧均存在盲区，**先移后观（`O5`）与单步贪心（`B5`）均因盲目赌错侧而 0% 失败**，必须先用 1 次低代价斜视角（`O4`）判定目标位于 `-Y` 侧再移动底盘；
  - 结合 M2D-2 的 `M3` 与 M2D.5 公平预算对照（见 [M2D.5 复核报告](file:///home/xiangchen/isaac/projects/mobile_manipulator/docs/research/experiments/exp03d_mobile_joint_greedy/20261217_exp03d_m2d5_stage_review_report.md)），上述自然分歧表明不同受限布局对“先观后移”与“先移后观”存在显著代价和成功率差异；至于学习型多步协同策略（Ch.4 Masked PPO）能否在更广未见分布上稳定超越强启发式分流规则（如 `B6`），仍需在后续未见开发布局与小规模试训中实证检验，**此处不提前下结论**。

### 4.2 第三章探索性物理样本审计与关键科研风险提示

全部 M2D 阶段累计落盘候选记录审计结果（严格通过 `OBSERVABLE_CANDIDATE_FEATURE_WHITELIST` 白名单校验，非法特征键 `0`、未执行候选非空标签 `0`）：

| 数据来源目录 | 候选总条数 | 真实物理执行数 | 执行 PASS / FAIL | 覆盖物体实例 | 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| M2C 正式种子数据集（`e8eaabd`） | `366` | `14` | `8 PASS / 6 FAIL` | `bottle, box_tall, can, can_wide, box` | 含 `S2a` 1V 瓶颈空抓与 `S1a/S3a/S5` 失败 |
| M2D-1 修正前诊断（`165927`） | `80` | `5` | `3 PASS / 2 FAIL` | `bottle, bottle_slim` | 含无摩擦滑移负样本（与驻车后分布不同，须标记隔离） |
| M2D-1 正式验证（`170843` + `172010`） | `128` | `8` | `8 PASS / 0 FAIL` | `bottle, bottle_slim, can` | 35 cm + 30 cm，驻车保持开启 |
| M2D-2 五基线配对（`173904`） | `726` | `26` | `26 PASS / 0 FAIL` | `bottle, bottle_slim, can, can_wide, box_tall` | 全部 5 物体实例覆盖 |
| M2D-3 动作顺序 + 15 探针（`182111`） | `688` | `35` | `35 PASS / 0 FAIL` | `bottle, bottle_slim, can_wide, box_tall` | 含 `rank 4/7` 及 `N3_moderate / N3_hard` 探针 |
| **M2D 合计（不含 M2C）** | **`1,622`** | **`74`** | **`72 PASS / 2 FAIL`** | 5 类实例 | 白名单违规 `0`，未执行非空标签 `0` |

> [!WARNING]
> **面向 M2D → M3 阶段性研究评审的核心坦诚提示（Ch.3 负样本稀缺现象）**  
> 开启电子驻车保持律后，M2D 全程凡通过 `L1–L4` 在线零真值规划并进入物理执行的抓取达到 **`69/69 (100%)` PASS**（即便在 `N3_hard` 强退化 `cErr=13.1 mm` 与 `rank=7` 探针上也全数抓起，反而是 `M3` 在 `N3_moderate` 下直接被规划器 `no_feasible_grasp` 拦截而非执行失败）。  
> 这带来一个必须在启动 M3 前由导师/独立评审共同决策的科研问题：
> 1. **对第四章（Ch.4 多步协同 RL）**：M2D-2 / M2D-3 已经给出硬核、无作弊的证据链（`30% → 90% → 100%` 协同潜力 + `45.8%` 代价压缩 + `M1/M3/S6` 明确自然分歧），**Ch.4 具备清晰充分的研究空间**。
> 2. **对第三章（Ch.3 学习型抓取可执行性评价）**：若继续仅在“理想驻车 + 默认高摩擦物体 + 理想掩膜”下对 `L1–L4` 筛完的 Top-1 候选训练二分类 MLP，**正样本将超过 95%，模型几乎没有超越确定性规划器的空间**。
>    - **备选方案 B1（强化物理不确定性以支撑 Ch.3 监督学习）**：在 M3 正式采集中引入**真实学习型分割器（重新在统一浅灰货架训练的 `SemanticSegmenter`）+ 物体物理域随机化（摩擦 `0.25–0.75`、质量 `0.12–0.45 kg`、偏心/窄颈高抓取位）+ 轻度底盘停靠误差（`±10–15 mm`）+ 隐蔽障碍物未观测状态**，使条件执行失败率落在健康的 `20%–35%`，并严格在未见布局 `H1–H4` 验证 MLP 是否显著优于启发式。
>    - **备选方案 B2（扩展 Ch.3 预测目标为“端到端完整可执行性”）**：将 Ch.3 模型升级为在**不做昂贵全轨迹 USD 校验前**，直接基于局部多视角特征与机器人相对几何预测候选/站位的端到端成功率（覆盖 L2–L4 隐性碰撞风险与 L5–L7 物理滑脱风险），既服务快速候选剪枝、又自然形成正负均衡（~40–60%）的高价值监督信号。
>    - **保底路线 A**：若经小规模验证 Ch.3 MLP 在未见集上无显著增益，则以第四章多步协同决策为核心主创新，第三章定位于“融合 3D 占据感知与舒适可达性的抓取可执行性建模与启发式/校准评价”。

---

## 5. 下一步建议（暂停等待阶段评审）

按照既定计划，M2D 至此全部收口，**暂不启动 M3 强化学习训练或大规模正式数据集采集**，建议先基于本报告与 [底层麦轮建模分析](file:///home/xiangchen/isaac/projects/mobile_manipulator/docs/research/experiments/exp03d_mobile_joint_greedy/20261216_mecanum_base_modeling_analysis.md) 进行一轮人工 / Codex 独立研究评审，重点拍板三件事：
1. **底层仿真模型**：确认采用方案 C（保持现有无摩擦平面支承 + Common Action 电子驻车保持，M4 再做停靠误差/死区鲁棒性消融）；
2. **第三章（Ch.3）定位与数据规模**：在方案 B1（加大感知/物理域随机化采集真实执行负样本）、B2（预测端到端 L2–L7 可执行性）与路线 A 之间拍板；
3. **第四章（Ch.4）RL 训练方案**：确认直接基于 M2D 已验证的 `DynamicActionSet (view ∪ base ∪ grasp)` 与固定局部 `task_frame` 启动 Shared-Scorer Masked PPO，并在独立预留未见布局 `H1–H4`（及进一步随机化货架场景）上评测。
