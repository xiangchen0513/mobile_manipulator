# 任务 2A：项目内 cuRobo 适配 xArm6 与同抓姿/绕障/RM4D 独立对照报告

- **日期**：2026-12-18
- **仓库分支 / 基线提交**：`research/active-view-ppo` @ `3bc54a2e8182d27704e3da9fef46da33f487ddf3`（保留第一批未提交交付，不修改上游 `third_party/curobo/`、冻结夹爪、`kinematics_v02.urdf`、`H1–H4` 与正式 `B5`）
- **硬件与独立运行环境**：个人笔记本 `ubuntu-22`（Intel i7-10875H 8c/16t, 15 GiB RAM, NVIDIA GeForce RTX 2060 6144 MiB, Driver 580.196.07, CUDA 13.0）；独立 Conda 环境 `env_curobo`（Python `3.10.22`, PyTorch `2.7.0+cu128`, Warp `1.18.0`），通过 `PYTHONPATH="$PWD/third_party/curobo:$PWD"` 强制使用项目内部源码 `/home/xiangchen/isaac/projects/mobile_manipulator/third_party/curobo/curobo/__init__.py`（上游 `NVlabs/curobo` 提交 `78fd485fa82d9b9a063fb4985e371814587e666a`，版本 `0.8.0.post1.dev43`）。
- **新增独立代码与入口**（不替换现有默认规划器 `GraspPlanner6D`）：
  - 模型适配与动态球体更新：[curobo_xarm6_model.py](../../../../mobile_manipulator/planning/curobo_xarm6_model.py)（由冻结 [kinematics_v02.urdf](../../../../description/runtime/kinematics_v02.urdf) 自动导出干净 6-DoF URDF 至 `generated/curobo_models/xarm6_parallel_comfort.urdf`，从 [parallel_gripper_usd_colliders.json](../../../../mobile_manipulator/assets/parallel_gripper_usd_colliders.json) 构建 170 机器人球 + 27 持物槽 = 197 球）
  - 多阶段抓取与退出规划器：[curobo_grasp_planner.py](../../../../mobile_manipulator/planning/curobo_grasp_planner.py)（接入 `MotionPlanner` + 独立全轨迹 `UsdCollisionValidator` 15 轴 OBB SAT 审计）
  - 验证与对照脚本：[verify_xarm6_model_alignment.py](../../../../launch/experiments/exp05_curobo/verify_xarm6_model_alignment.py)、[run_task2a_curobo_benchmark.py](../../../../launch/experiments/exp05_curobo/run_task2a_curobo_benchmark.py)、[run_task2a_detour_and_timing_followup.py](../../../../launch/experiments/exp05_curobo/run_task2a_detour_and_timing_followup.py)
- **原始归档数据**：
  - [xarm6_model_alignment_verification.json](../../../../generated/experiments/exp05_curobo/xarm6_model_alignment_verification.json)
  - [task2a_curobo_benchmark_summary.json](../../../../generated/experiments/exp05_curobo/task2a_curobo_benchmark_summary.json)
  - [task2a_detour_and_timing_followup.json](../../../../generated/experiments/exp05_curobo/task2a_detour_and_timing_followup.json)
  - 保存轨迹（供任务 2C PhysX 抽检）：`generated/experiments/exp05_curobo/task2a_saved_trajectories.json`、`task2a_verified_detour_trajectories.json`

---

## 一、核心结论摘要

1. **模型与运动学一致性（2A.1）**：项目内 cuRobo 对 xArm6 + 冻结平行夹爪 + D435 腕部支架的 FK/TCP 核验在 7 组命名构型 + 200 组随机舒适构型 × 3 组底盘位姿（共 207 组）上与现有 `UrdfArmChain`、`UsdCollisionValidator`、`FastConstrainedIK` 完全对齐：**最大位置误差 `0.000175 mm`，最大姿态误差 `0.000018°`**，舒适限位对齐误差 `9.87e-8 rad`；27/27 无碰目标 IK 全解且 `0.00e+00 rad` 舒适越界；共享 GPU `link_spheres` 张量实现开闭指距与 `attached_object` 的零拷贝就地更新。
2. **同抓姿规划与绕障能力（2A.2）**：
   - **同候选正例与 IK 挽救**：在 `C01/C02/C03/C04/C09/C10` 在线回放与 `C05–C08` 离线杯沿探针的 18 组同候选对照中，cuRobo **100% 复现自研规划器全部通过用例**，并在同一安全约束与独立 OBB 审计下**挽救了 6/6 自研 `L2_ik` 假阴性失败**（含 `C03/C04` 的安全 `+5.0 mm` 掌隙 `front_offset` 解 `off_0035 / off_0026`，证明此前自研规划器把它们判无解并非运动学不可达，而是 6 种子 `FastConstrainedIK` 局部收敛不足）；同时在 `C10` 2/2 通道阻挡负例中安全拒绝，不放过邻物碰撞。
   - **构型舒适性与行程收益**：从舒适观察态（`SV_front_mid`）直接规划时，cuRobo 无需经由自研固定中转点 `q_transit`，总关节行程减少 **47%–54%**（`C02: 5.86 → 2.70 rad`、`C04: 6.66 → 3.51 rad`），腕部行程减少 **51%–72%**，TCP 精度由 `1.52–3.37 mm` 提至 `0.00 mm / 0.00°`，全程 0° 舒适越界。
   - **最小绕障对照与球体近似盲区**：在 `D01_mid_air_post_from_SV_left`（悬空障碍阻断直连，自研撞穿 `-36.92 mm` 失败）中，cuRobo 以默认 `collision_sphere_buffer=2 mm` 虽规划绕过（`raw=True`），但因 `xarm_link6` 内接球棱角欠包络（中位 `5.09 mm`）在独立 OBB 审计中仅余 `+0.40 mm < 5 mm` 被拦截；将 `sphere_buffer` 提至 **`8 mm`** 后，cuRobo 成功绕行且通过独立 15 轴 OBB SAT 审计（`pre_clr = +8.29 mm`、`ext_clr = +19.48 mm`、总行程 `4.33 rad < 自研 5.27 rad`）。该反例直接证实：**cuRobo 球体碰撞仅能作规划内部代理，必须保留独立精确 OBB 审计作为最终放行门槛**。
   - **已暴露的边界限制**：① 冻结停放态 `q_home`（`q2=-94.0°, q3=-2.6°`）位于 `XARM6_COMFORT_LIMITS_DEG` 之外，cuRobo 启用严格舒适 URDF 限位时需先经固定展开段 `q_home → q_ready_comfort`（导致若上方横梁正挡在展开段如 `D03` 会早败于 `L3_home_unfold`）；② 当障碍紧贴固定直进/直退通道（`D04/D05`）时，线性末端轨迹阶段 `approach_linear` 无法横向绕开（物理走廊本身不允许直插，需改换候选或站位）。
3. **RM4D / TCP / 扇区 / Top-K / 多分支 IK / 硬件限位拆解（2A.3）**：
   - 在 7 组有解 `obs_replay_v1` 候选池（226 候选、94 全池可行）中，`K=16` 下 **`M4_rm4d_rank_only_K16`（仅排序不硬筛）召回 78/94（83.0%）**，显著优于原硬过滤 `M1`（`63/94, 67.0%`）和无 RM4D 原始顺序 `M5`（`52/94, 55.3%`）；7 组均未丢掉最后一个可行解。
   - 在 180 组货架边界位姿网格（`x=1.05..1.22 m, y=-0.28..+0.28 m, tcp=142 mm`）上：舒适无碰解为 `37/180`（自研单分支 `37` = 多分支 `37` = cuRobo IK `37`）；`RM4D > 0` 漏掉的舒适无碰解为 **`0/37`**（仅 1 组纯 IK 边界格在直查 `tcp=142` 为 0、经 `+13 mm` TCP 等效折算归零）。
   - **离线诊断专用**的原始硬件限位可得 `67/180` 无碰解（多出 `+30` 组），但这 **30/30（100%）** 均超过腕部线束舒适限位（`|q4|>60°` 或 `|q6|>120°`，仅 3/30 同时超肘/肩限位），证明舒适限位收缩几乎完全由腕部线束保护主导，工程上不得为追求可达性擅自放宽。
4. **耗时、显存与工程分工（2A.4）**：RTX 2060 6 GB 上（197 球 × 38 场景长方体），冷构建 `1.58 s`、首次 CUDA/Warp 热身 `12.97 s`；热身后单段 `plan_pose_free` 中位 **`874.0 ms`**（`871.3–876.4 ms`, 8/8 OK），完整 5 阶段货架抓取规划 cuRobo 耗时中位 **`4,566.6 ms`**（单段 `885–946 ms`）+ 独立 OBB 审计 `408.6 ms` → 端到端 **`5,025.0 ms`**（自研同候选 `385.3 ms`，约慢 13×）；PyTorch 峰值显存 `189.6 MiB`（预留 `322.0 MiB`、`nvidia-smi` 实测进程总占 `481 / 6144 MiB`，剩余 `5.1 GiB`）。因此，**不适合直接对全部 `K=16` 候选逐一盲调 cuRobo**；合理分工为：`RM4D 仅排序 + 快速初筛/IK → 对 Top-1..3 或遇绕障/自研 L2 失败时调用 cuRobo → 统一独立 OBB 审计放行`。

---

## 二、2A.1 模型对齐、碰撞球保真度与 FK/IK 核验

### 2.1 坐标系、URDF 导出与开闭指/持物动态几何
- **基座与臂基变换**：沿用 `merged_frames_v02.json` 固定底盘-臂基偏置 `t_base_to_arm = (+0.165, 0.0, +0.200) m`（无旋转）；cuRobo 运行在底盘坐标系 `base_footprint` 下，世界坐标系中的货架与观测障碍长方体按当前 `base_pose = (bx, by, byaw)` 实时变换到 `base_footprint` 写入 `WorldConfig`。
- **URDF 与关节顺序**：自动从冻结 [kinematics_v02.urdf](../../../../description/runtime/kinematics_v02.urdf) 提取 6 个驱动旋转关节 `xarm_joint1..xarm_joint6`，冻结 `base_footprint → xarm_link_base` 及固定末端工具帧 `xarm_tcp_142`（`+0.142 m`）与 `xarm_tcp_155`（`+0.155 m`）；关节限位直接写入 `XARM6_COMFORT_LIMITS_DEG`（与系统配置最大差 `9.87e-8 rad`）。
- **连杆球体与 D435 支架保真度**：以 [parallel_gripper_usd_colliders.json](../../../../mobile_manipulator/assets/parallel_gripper_usd_colliders.json) 中真实 USD OBB 边界为源（`xarm_link6` OBB 尺寸 `118.18 × 103.07 × 130.15 mm`，已完整包络掌部及 `+80.4 mm` D435 腕部支架；左右平行手指各 `32.0 × 31.93 × 66.93 mm`），生成面内切多球覆盖（零外溢 `max_face_overrun <= 0.001 mm`）：

| 连杆 | 球数量 | 球半径 (mm) | USD OBB 尺寸 (mm) | 最大面外溢 (mm) | 表面中位欠包络 (mm) | 表面棱角最大欠包络 (mm) |
|---|---:|---:|---|---:|---:|---:|
| `xarm_link1..link5` | 68 | 21.21–35.79 | 见 JSON | ≤0.001 | 7.21–11.92 | 19.97–42.03 |
| `xarm_link6`（含掌+D435 支架） | 36 | 16.27 | `118.2 × 103.1 × 130.2` | 0.000 | 5.09 | 15.67 |
| `xarm_left_finger` / `right_finger` | 各 16 | 7.98 | `32.0 × 31.9 × 66.9` | 0.000 | 2.20 / 2.24 | 6.12 / 5.95 |
| `base_footprint`（移动底盘） | 34 | 25.0–75.0 | 车体+底座 | 0.000 | — | — |
| `attached_object` 槽位（持物动态更新） | 27 | 动态 | 由在线 `HeldObjectSpec` 实时填入 | 0.000 | — | — |
| **合计** | **197** | — | — | **≤0.001** | — | — |

- **共享 GPU 张量动态同步**：核实 `MotionPlanner` 内部 `ik_solver`、`trajopt_solver` 与 `graph_planner` 指向同一份 `link_spheres` GPU 张量（`same_ik_traj=True, same_graph_traj=True`）。在预抓取/接近阶段写入当前候选的 `pregrasp_gap_m` 指距球位置、关闭 `attached_object`（半径置负）；在微抬/抽出/外抬阶段切换为闭合指距并按在线 `HeldObjectSpec` 写入最多 27 个持物包络球，无需重建图或重新编译 CUDA Graph。

### 2.2 FK / TCP 与 IK 一致性核验
覆盖 7 组命名构型（`q_home`、`q_ready_comfort`、`SV_front_mid`、`SV_left_oblique`、`zeros_comfort_clipped`、`shelf_side_grasp_like`、`top_down_grasp_like`）与 200 组随机舒适构型 × 3 组底盘位姿（`(0,0,0)`、`(0.28,0,0)`、`(0.35,-0.18,0.37)`）：

| 对照对 | 样本数 | 最大位置误差 (mm) | 平均位置误差 (mm) | 最大姿态误差 (°) | 平均姿态误差 (°) |
|---|---:|---:|---:|---:|---:|
| `xarm_link6` vs `UrdfArmChain` | 207 | `0.000137` | `0.000053` | `0.000018` | `0.000006` |
| `xarm_link6` vs `UsdCollisionValidator` | 207 | `0.000137` | `0.000053` | `0.000018` | `0.000006` |
| `xarm_tcp_142` vs `FastConstrainedIK` | 207 | `0.000175` | `0.000062` | `0.000018` | `0.000006` |
| `xarm_tcp_155` vs `FastConstrainedIK` | 207 | `0.000168` | `0.000062` | `0.000018` | `0.000006` |

- **IK 一致性**：对 27 组已知舒适无碰构型做 FK→cuRobo IK 反向求解：**`27/27` 成功**，最大位置残差 `2.25 mm`、最大姿态残差 `0.083°`、舒适限位越界 **`0.00e+00 rad`**（多分支均值 `1.11` 支）。

---

## 三、2A.2 同抓姿规划对照与绕障能力验证

### 3.1 严格公平与安全对齐规则
- **绝不依赖关闭夹爪/掌部碰撞过关**：
  - `free_to_pregrasp`：开启完整静态货架/桌面 + 全部观测邻物 + **在线目标代理障碍**，全臂与指掌均启用碰撞检测；
  - `approach_linear`：仅禁用“目标代理障碍”一项（保留全部静态结构、全部观测邻物、自碰撞及指掌全部球体），配合 `ToolPoseCriteria` 约束直线接近；
  - `micro_lift / shelf_extract / post_lift`：切换至闭合指距并激活在线 `HeldObjectSpec` 持物球体（禁用目标代理以防与自身持物重叠，保留全部环境/邻物/静态结构碰撞）；
  - **独立后验审计**：对 cuRobo 输出的每一段密采样轨迹重新通过项目既有 `UsdCollisionValidator`（15 轴精确 OBB SAT、闭合扫掠腔邻物检查、非裁切 `HeldObjectSpec` 抽出扫掠、TCP 位置/姿态误差及全轨迹 `XARM6_COMFORT_LIMITS_DEG` 核查）。**未通过独立 OBB 审计者一律记为失败**。
- **未对齐假设显式记录**：冻结停放态 `q_home = [-4.0°, -94.0°, -2.6°, -0.5°, +97.2°, -2.3°]` 的 `q2/q3` 位于舒适限位（`q2 ≥ -75°, q3 ≤ -15°`）之外。自研规划器通过线性段 `q_home → q_transit` 过渡；cuRobo 若从 `q_home` 出发，先执行一段经独立 OBB 校验的无碰展开 `q_home → q_ready_comfort`（`[-4°, -55°, -60°, 0°, +115°, -2.3°]`），再进入 cuRobo 规划。从舒适区内的观察态（如 `SV_front_mid`、`SV_left`）出发时，cuRobo 直接从当前关节规划（`used_home_unfold=False`）。

### 3.2 同候选、同初态逐例对照（18 组：14 在线回放 + 4 离线杯沿探针）

| 类别 | 场景 / 视角 | 起始构型 | 候选 ID（掌隙） | 自研 `GraspPlanner6D` | cuRobo + 独立 OBB 审计 | TCP 误差 自研 vs cuRobo | 总行程 / 腕部行程 (rad) | 最小操作舒适裕度 (°) |
|---|---|---|---|---|---|---:|---:|---:|
| 在线正例 | `C01` 桌面轻盒 1v | `q_home` | `off_0087` (12.9 mm) | **PASS** (182 ms) | **PASS** (4.39 s) | 1.52 mm / **0.00 mm** | 5.44→6.13 / 3.11→3.77 | 15.7 vs 15.5 |
| 在线正例 | `C01` 桌面轻盒 1v | `q_home` | `off_0088` (12.9 mm) | **PASS** (178 ms) | **PASS** (4.41 s) | 1.89 mm / **0.00 mm** | 5.48→6.16 / 3.15→3.78 | 14.5 vs 14.4 |
| **自研漏解挽救** | `C01` 桌面轻盒 1v | `q_home` | `off_0075` (9.5 mm) | **FAIL** `L2_ik` | **PASS** (4.38 s, `ext +34.9 mm`) | — / **0.00 mm** | — / 5.88 (3.62) | — vs **17.6** |
| 在线正例 | `C02` 货架轻盒 1v | `q_home` | `off_0087` (12.9 mm) | **PASS** (427 ms) | **PASS** (5.60 s) | 1.52 mm / **0.00 mm** | 5.44→6.13 / 3.11→3.77 | 15.7 vs 15.5 |
| 在线正例 | `C02` 货架轻盒 1v | `q_home` | `off_0088` (12.9 mm) | **PASS** (420 ms) | **PASS** (5.59 s) | 1.89 mm / **0.00 mm** | 5.48→6.16 / 3.15→3.78 | 14.5 vs 14.4 |
| **自研漏解挽救** | `C02` 货架轻盒 1v | `q_home` | `off_0075` (9.5 mm) | **FAIL** `L2_ik` | **PASS** (5.54 s, `ext +34.9 mm`) | — / **0.00 mm** | — / 5.88 (3.62) | — vs **17.6** |
| **观察态出发** | `C02` 货架轻盒 1v | `SV_front_mid` | `off_0087` (12.9 mm) | **PASS** (442 ms) | **PASS** (5.19 s) | 1.52 mm / **0.00 mm** | **5.86→2.70 (-54%) / 4.36→1.22 (-72%)** | 15.7 vs 15.5 |
| 窄掌隙对照 | `C03` 桌面长盒 2v | `q_home` | `off_0043` (1.3 mm) | **PASS** (131 ms) | **PASS** (4.32 s) | 3.37 mm / **0.00 mm** | 6.24→6.92 / 4.85→5.51 | 6.4 vs 4.5 |
| **自研漏解挽救** | `C03` 桌面长盒 2v | `q_home` | `off_0035` (**5.0 mm 偏心**) | **FAIL** `L2_ik` | **PASS** (4.35 s, `ext +30.5 mm`) | — / **0.00 mm** | — / 8.17 (8.35) | — vs **3.2** |
| **自研漏解挽救** | `C03` 桌面长盒 2v | `q_home` | `off_0026` (**5.0 mm 偏心**) | **FAIL** `L2_ik` | **PASS** (4.43 s, `ext +37.5 mm`) | — / **0.00 mm** | — / 8.58 (9.74) | — vs 0.1 |
| 窄掌隙对照 | `C04` 货架长盒 2v | `q_home` | `off_0043` (1.2 mm) | **PASS** (398 ms) | **PASS** (5.61 s) | 2.96 mm / **0.00 mm** | 6.23→6.92 / 4.82→5.49 | 7.5 vs 5.2 |
| **自研漏解挽救** | `C04` 货架长盒 2v | `q_home` | `off_0035` (**5.0 mm 偏心**) | **FAIL** `L2_ik` | **PASS** (5.66 s, `ext +30.5 mm`) | — / **0.00 mm** | — / 8.12 (8.26) | — vs **3.8** |
| **自研漏解挽救** | `C04` 货架长盒 2v | `q_home` | `off_0026` (**5.0 mm 偏心**) | **FAIL** `L2_ik` | **PASS** (5.94 s, `ext +37.5 mm`) | — / **0.00 mm** | — / 8.54 (9.65) | — vs 0.1 |
| **观察态出发** | `C04` 货架长盒 2v | `SV_front_mid` | `off_0043` (1.2 mm) | **PASS** (411 ms) | **PASS** (5.24 s) | 2.96 mm / **0.00 mm** | **6.66→3.51 (-47%) / 6.07→2.95 (-51%)** | 7.5 vs 5.2 |
| 视线遮挡 | `C09` 货架视线邻物 2v | `q_home` | `off_0041` (9.2 mm) | **PASS** (417 ms) | **PASS** (5.77 s) | 1.85 mm / **0.00 mm** | 5.38→6.09 / 3.17→3.86 | 14.5 vs 14.4 |
| 边界同败 | `C09` 货架视线邻物 2v | `q_home` | `off_0045` (9.1 mm) | FAIL `L2_ik` | FAIL `L3_transit_pregrasp` | — | — | — |
| **通道负例** | `C10` 货架通道邻物 2v | `q_home` | `C04_safe_in_C10` | **SAFE REJECT** `L2_ik` | **SAFE REJECT** `L4_approach` | — | — | — |
| **通道负例** | `C10` 货架通道邻物 2v | `q_home` | `off_0044_bypass_s2` | **SAFE REJECT** `-20.1 mm` | **SAFE REJECT** `L4_approach` | — | — | — |
| *离线探针* | `C05–C08` 马克杯 2v (×4) | `q_home` | `mug_front_rim_pinch` | **4/4 PASS** (241–795 ms) | **4/4 PASS** (4.34–5.52 s) | 2.01–2.92 mm / **0.00 mm** | 5.27–5.40 → 5.60–5.70 | 20.0 vs 9.2–9.5 |

**关键发现**：
1. **`C03/C04` 安全 `+5.0 mm` 偏心解为何在第一批没能打败窄掌隙 `off_0043`？** 第一批中 `C` 的候选池本身就生成了安全的 `+5.0 mm` 掌隙 `front_offset` 解（`off_0035` 与 `off_0026`），但自研 `FastConstrainedIK`（仅 6 固定种子 + `±0.02 rad` 内部裁剪 + `0.45 rad` 步长刚性门槛）全部将其误判为 `L2_ik` 无解！cuRobo 凭 32 种子 GPU IK + B 样条 TrajOpt 将其全部以 `0.00 mm / 0.00°` 精度与 `+30.5..+37.5 mm` 抽出净空救回（且全程 0° 舒适越界），直接揭示了自研规划器的核心短板。
2. **多分支 `180°` 翻转差异（`C05–C08`）**：在离线杯沿探针上，自研选择了 `flipped_180=True`（`|q6|≈87°`，舒适裕度 `20.0°`），而 cuRobo 选到了 `flipped_180=False`（`|q6|≈110.5°`，裕度 `9.2°–9.5°`）。两者均安全通过，但提示 cuRobo 默认优先缩短局部关节位移，而非像自研一样显式最大化关节边界裕度。

### 3.3 最小绕障对照与 `sphere_buffer` 敏感性实验

| 对照 ID | 障碍设置与起始态 | 自研 `GraspPlanner6D` | cuRobo (`buffer=2 mm`) | cuRobo (`buffer=8 mm`) | 诊断结论 |
|---|---|---|---|---|---|
| **`D01_mid_air_post_from_SV_left`** | 从左侧观察态出发，中前方悬空障碍 `(x=0.72..0.78, y=+0.08..+0.18, z=0.56..0.80)` 阻断直连 | **FAIL** `L3_transit_pregrasp`（`xarm_link6` 撞穿 **`-36.92 mm`**） | `raw=True` 但 **独立审计 FAIL**（`pre_clr = +0.40 mm < 5 mm`，`link6` 球棱角欠包络擦障） | **PASS (`raw=True, aud=True`)**：`pre_clr = +8.29 mm`、`app_clr = +20.77 mm`、`ext_clr = +19.48 mm`、总行程 `4.33 rad`（小于自研 `5.27 rad`） | **实证 cuRobo 具备自研缺失的 3D 绕障轨迹优化能力，同时证实必须以 `buffer≥8 mm` + 独立 OBB 审计兜底** |
| `D02_center_transit_pillar_from_home` | 正中挡柱 `(x=0.66..0.73, y=-0.04..+0.08, z=0.62..0.82)` | FAIL `L2_ik` | FAIL `L3_transit_pregrasp` | — | 同为物理不可绕/目标过窄负边界 |
| `D03_upper_bar_blocking_q_transit` | 正上方横梁 `(x=0.52..0.66, y=±0.20, z=0.72..0.84)` 从 `q_home` 出发 | FAIL `L3_transit` (`-138.9 mm`) | FAIL `L3_home_unfold` (`-21.0 mm`) | — | 暴露 `q_home → q_ready_comfort` 固定展开段在头顶有障碍时的局限 |
| `D04_upper_bar_from_SV_front_mid` | 从舒适区 `SV_front_mid` 出发，上方横梁 `(x=0.55..0.68, y=±0.20, z=0.72..0.84)` | FAIL `L3_transit` (`-143.1 mm`) | — | `free_to_pregrasp=ok` 但 `approach_linear=failed`（横梁距直进通道 `-20.1 mm`） | cuRobo 成功压低肘部绕到 `pregrasp`，但直进走廊被占导致 `approach_linear` 正确拒止 |
| `D05_left_wing_from_SV_left_oblique` | 从左斜态出发，左前挡板 `(x=0.66..0.74, y=+0.10..+0.24, z=0.54..0.78)` | FAIL `L3_transit` (`-98.2 mm`) | — | `free_to_pregrasp=ok` 但 `approach_linear=failed`（挡板距直进通道 `-8.0 mm`） | 同上：自由空间绕障通过，但直进段几何被阻 |

---

## 四、2A.3 RM4D / TCP / 方位扇区 / Top-K / 多分支 IK 与原始硬件限位拆解

### 4.1 同一回放候选池上的 RM4D 与 Top-K 消融（7 组有解用例，共 226 候选、94 全池可行）

| 筛选模式 | 总调用次数 | 命中可行解数（/94） | 召回率 | 丢掉最后一个可行解用例数 | 结论 |
|---|---:|---:|---:|---:|---|
| `M1_orig_rm4d_filter_K16`（原 RM4D>0.05 硬过滤 + 排序） | 112 | 63 | 67.0% | 0 / 7 | 有正收益但硬截断丢弃部分可解偏心/边界候选 |
| `M2_tcp_comp_rm4d_filter_K16`（+13 mm TCP 折算 + 硬过滤） | 112 | 63 | 67.0% | 0 / 7 | 回放池中与 `M1` 持平 |
| `M3_no_sector_rm4d_filter_K16`（去方位扇区 + 硬过滤） | 112 | 63 | 67.0% | 0 / 7 | 当前候选分布下扇区未造成漏解 |
| **`M4_rm4d_rank_only_K16`（仅 RM4D 排序，不硬过滤）** | **112** | **78** | **83.0%** | **0 / 7** | **最优策略：同预算 `K=16` 下召回较原版 +16.0 pp，较无 RM4D +27.7 pp** |
| `M5_no_rm4d_raw_K16`（关闭 RM4D，按原始几何顺序） | 112 | 52 | 55.3% | 0 / 7 | 显著劣于 RM4D 排序（尤其 `C03/C04 1v` 仅 4/11 = 36.4%） |
| `M6_full_pool_all`（Oracle 全池上界） | 226 | 94 | 100.0% | 0 / 7 | 参照上界 |

### 4.2 货架边界 180 位姿网格：TCP 折算、多分支 IK 与原始硬件限位（仅离线诊断）
测试网格：`x ∈ {1.05, 1.12, 1.18, 1.22} m` × `y ∈ {-0.28, -0.14, 0.0, +0.14, +0.28} m` × `pitch ∈ {60°, 75°, 90°}` × `az ∈ {-35°, 0°, +35°}`（`tcp = 142 mm`，共 180 位姿）：

| 审计指标 | 数量（/180） | 说明 |
|---|---:|---|
| 舒适限位精确 IK 可解 | 49 | — |
| 舒适限位 + 无碰（自研单分支 / 多分支 / cuRobo IK） | **37 / 37 / 37** | 在标准静态货架单点 IK 上，三者覆盖集合一致；cuRobo 优势主要体现在紧裕度多段连续轨迹求解（3.2 节） |
| `RM4D=0` 但舒适 IK 可解（直查 vs TCP 等效折算） | **1 → 0** | 13 mm TCP 差仅影响 1 个极边 IK 格，折算后完全消除 |
| `RM4D=0` 或 `<0.05` 但舒适**无碰**可解 | **0** | 舒适无碰解零漏检 |
| *【仅离线诊断】原始硬件限位 IK / 无碰可解* | *87 / 67* | *比舒适限位多 `+30` 个无碰解* |
| *【仅离线诊断】额外 30 个硬件解中超出腕部线束舒适限位者* | ***30 / 30 (100%)*** | *全部触发 `|q4|>60°`（如 `73°–136°`）或 `|q6|>120°`（仅 3/30 同时超肘/肩限位）；严禁用于物理执行* |

---

## 五、2A.4 独立耗时、峰值显存与工程复用边界

在 RTX 2060 6 GB 上，以已验证可行的 `C02_shelf_simple_box::off_0087`（`SV_front_mid`, 197 球 × 38 长方体场景）连续测量（独立于 Isaac Sim，见 `task2a_detour_and_timing_followup.json`）：

| 指标 | cuRobo (`env_curobo`, RTX 2060) | 自研 `GraspPlanner6D` (CPU) | 备注 |
|---|---:|---:|---|
| 冷构建（加载模型 + 初始化规划器） | `1.581 s` | — | 单次启动开销 |
| 首次规划热身（CUDA Graph / Warp 编译） | `12.970 s` | — | 每进程首次发生 |
| 热身后单段 `plan_pose_free`（8 次） | **中位 `874.0 ms`**（`871.3–876.4 ms`, 8/8） | — | 含 PRM + TrajOpt |
| 热身后完整 5 阶段抓取（5 次） | **cuRobo 中位 `4,566.6 ms`**（`4,540.9–4,578.5 ms`） | `385.3 ms`（`382.8–418.7 ms`） | 5 段耗时：`free 885 + app 887 + mlift 946 + ext 928 + plift 930 ms` |
| 独立 15 轴 OBB 审计耗时 | `408.6 ms` | 已内含 | 密采样全轨迹二次核验 |
| 端到端单候选耗时（热身后） | **`5,025.0 ms`**（`4,993.8–5,066.1 ms`） | **`385.3 ms`** | 约慢 13×（主因：197 球 × 38 长方体 = 7,486 球-盒对，为官方 Franka 示例 `61×2=122` 对的 61×） |
| 不可行候选快速失败耗时 | `~168 ms`（首段即败） | `~58–109 ms` | — |
| GPU 峰值显存（独立规划进程） | PyTorch 分配 **`189.6 MiB`** / 预留 **`322.0 MiB`** / `nvidia-smi` **`481 / 6144 MiB`** | 0 MiB | 仍余 `5,257 MiB`，笔记本单卡轻量可用；与 Isaac Sim 共存时采用离线文件回放分进程串行，避免显存竞争 |

**模块职责划分建议**：
- **适合交由 cuRobo**：① 复杂/窄廊/非固定初态的 3D 避障过渡（`free_to_pregrasp`）；② 紧裕度或自研 `FastConstrainedIK` 局部收敛失败候选的多阶段 B 样条求解（挽救 `C03/C04 off_0035` 等）；③ 舒适观察态直接出发的短行程低绕腕轨迹。
- **仍必须由本平台任务逻辑负责**：① `RM4D` 仅排序初筛与 `K` 预算控制；② 严格目标特异接触授权、闭合扫掠腔邻物检查及在线点云/估计几何 `HeldObjectSpec` 构建；③ 基于真实 USD OBB 的 15 轴 SAT 独立安全审计（封堵 `2 mm` 球体棱角欠包络风险）；④ 货架抽出余量计算与 `q_home` 折叠态安全展开策略。

---

## 六、可复现命令

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
PY="$HOME/miniconda3/envs/env_curobo/bin/python"

# 1) 验证项目内 cuRobo 导入路径、xArm6 URDF/球体保真度与 FK/IK 一致性
PYTHONPATH="$PWD/third_party/curobo:$PWD" "$PY" -Bu \
  launch/experiments/exp05_curobo/verify_xarm6_model_alignment.py

# 2) 运行 18 组同候选对照、绕障基线、RM4D/Top-K/边界网格/硬件限位拆解
PYTHONPATH="$PWD/third_party/curobo:$PWD" "$PY" -Bu \
  launch/experiments/exp05_curobo/run_task2a_curobo_benchmark.py

# 3) 运行 feasible 候选热身计时、VRAM 与 sphere_buffer=8mm 绕障复核
PYTHONPATH="$PWD/third_party/curobo:$PWD" "$PY" -Bu \
  launch/experiments/exp05_curobo/run_task2a_detour_and_timing_followup.py
```

> 代表性 cuRobo 轨迹（含 `C02`、`C04` 挽救解 `off_0035` 及 `D01` 绕障轨迹）的真实 PhysX 120 Hz 执行验证统一归档于任务 2C 联合验证报告中。

---

## 七、2026-12-21 第二批阶段性评审文字勘误（保留原始数据不变）

1. **`D01` `+6.53 mm` 净空适用范围**：该净空值来自实际执行关节路点与**虚拟障碍物**的 15 轴 OBB 几何复核，目前尚未完成实体 PhysX 障碍物下逐物理步的完整绕障碰撞验证。
2. **规划器路由边界**：本阶段继续保留自研 `GraspPlanner6D` 作为独立基线对照，暂不落地混合规划路由。
3. **RM4D 消融结论边界**：本文中的 RM4D 拆解结果仅说明其当前具有一定的候选排序价值，尚不足以证明其最终必要性；正式 RM4D 改进与 cuRobo 批量 IK 路线消融等待后续专项实验决定。
