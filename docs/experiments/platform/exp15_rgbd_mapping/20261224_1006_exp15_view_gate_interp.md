# exp15G–I 观察限位、统一感知校验与插值动态语义补验

2026-12-24 · platform · exp15_rgbd_mapping · Q2、Q3、Q12 · 待复核

## 结论与边界

**15H 统一感知校验与跨进程输入绑定已闭环；15I 修复了 CPU 三线性未知哨兵污染并拆分了 15F 动态辅助掩膜的历史与当前态，同时在 GPU 实测中证实 cuRobo 默认模式对 B2 未知边界存在 `+10.0 m` 哨兵漏碰反例；15G 定位了全链路限位检查差异、求得了不靠钳位 J4 且可与正视双向直连的实验侧左右斜视舒适备选，并在 `C06 SV_front_mid` 单视合法起点下走通了双后端 10 mm 预抓位规划（`edgegrasp_std` 1/4，`offcenter_analytical` 停于 L1）。**

- **15H（统一候选与建图逐帧校验、输入绑定及多视身份确认，纯 CPU）**：候选准备与 B1/B2 建图入口已改为共用无 `assert` 依赖的 `validate_and_bind_frame_perception` 与 `verify_multiview_target_identity`，并在跨进程读回时经 `verify_bound_frame_decision` 校验输入数组与元数据 SHA-256 绑定。`python3 -O` 下全部 **14/14 项**检验通过：缺证据三标量调用（`target_found=True, status='detected_single', pts=30`）与 Codex 只读 `fixture`（29 px C06 首帧、错帧号+`oracle` 瓶子）均严格返回**零排除**；29 点、错帧号、`oracle`、缺失关键元数据、坏掩膜形状、全坏深度、双视一帧失败均禁止删目标深度与贡献目标点且保留可信环境深度；不可信原帧（坏深度形状/非正焦距）整帧拒入建图；空间分离多视实例触发 `stop_cross_instance_fusion`；篡改文件或伪造判定均抛 `ValueError`；`C01`/`C10` 继续拒绝；合法原始 15A 输入精确复现 **37,428 点（C06 双视）** 与 **21,372 点（`occ_bottle` 单视）**，诊断邻物参考掩膜仅在隔离分支保留。
- **15I（边界三线性去污染、GPU 碰撞实测与 15F 三层动态语义，CPU + 离线 GPU）**：
  - **CPU 严格全角点查询**：在 B2 瓶子主图重放中，精确体素中心 `(27,45,6)` 及零权重邻角未知的棱/面点均返回可靠负距离（`-14.1421` / `-13.1066` / `-11.7050 mm`）；一旦正权重沾到未知哨兵，如 `(27.25,45,6)`（`+2.5 mm`），`raw_distances_m = +2489.3935 mm` 仅作诊断留存，严格可靠距离返 `None/NaN`（`reliable=False`）。
  - **cuRobo GPU 实测与误放反例（保留反例，禁止宣称可执行）**：cuRobo V2 底层 Warp 核（`third_party/curobo/curobo/_src/geom/data/data_voxel.py:876-897`）对网格内部 8 角点执行**无掩膜 `float16` 三线性插值**，碰撞代价为 `max(0, activation_distance + radius - sdf)`。在 **B2 默认模式**（未知填 `+10.0 m`）下，`(27.25,45,6)` 处即使使用 `r = 30 mm` 球体且 `activation = 8 mm`（38 mm 检测半径），GPU 仍返回 **`in_collision=False, cost=0.000 mm`（严重漏碰）**；**B2 保守模式**（未知 `-5 mm`）可消除该误放（`r=20 mm` 代价 `31.859 mm`），但旧 `0034` 轨迹 81/81 航点全部触发未知区碰撞。因 cuRobo `VoxelGrid` 无底层未知掩膜通道，适配层在非保守模式下无法为未知边界提供可靠安全保证，**明确保留反例并禁止凭 GPU 默认模式代价为零宣称可执行**。
  - **旧 `0034` 轨迹球心复算（仅覆盖球心）**：`13,770` 次球心检查中，严格全非零权重角点观测覆盖为 **B1 `1,343` 次（9.75%，剔除 279 次）**、**B2 `1,371` 次（9.96%，剔除 249 次）**；严格球心最小 ESDF 净空维持 **B1 `7.866 mm` / B2 `17.378 mm`**，其余约 90% 球心落于图内未知或网格外，不构成全臂或球体积正净空。
  - **15F 动态语义拆分（三层分列，未调衰减）**：辅助掩膜已分离历史累计与最近有效当前态（无深度帧 `C3`/`S4` 当前态零变化不误清）；移走盒体喂入 2 帧背景（`S3`）后，两后端历史重叠格保持 `1,176` 格，**当前有效重叠格降为 `0` 格**（全部 `1,176` 格转入 `camera_current_free_mask`，当前表面带与 `ref_S3` 差异由 `1,176` 降为 `0`）。但后端距离场与规划器碰撞层清晰分离：**B2 后端 ESDF 与 `ref_S3` 最大差 `0.000 mm`、规划器碰撞清除（`0.0 mm`）**；**B1 后端 ESDF 相对 `S2` 逐体素零变化、相对 `ref_S3` 最大差 `400.1465 mm`、盒前规划器碰撞维持 `True (20.0 mm)`**，绝不因辅助当前掩膜翻转而宣称 B1 清除了旧障碍。
- **15G（观察限位审计、实验侧斜视备选与 `C06 SV_front_mid` 单视验证，CPU + 离线 GPU）**：
  - **全链路限位审计**：公共表 `SV_front_{mid,high,low}` 全部满足舒适与 URDF 限位；`SV_{left,right}_oblique` 仅 `J4 = ±65.89°` 超舒适 `±60°`（未超 URDF 硬限位）；`exp04` 开发集 20 帧中正视 `10/10` 合法、左斜视 `10/10` 仅 `J4` 超限；`exp13` 单幕 `C02`（2,978 步）全程 **URDF 硬限位 0 步越界**，舒适软限位越界分布为实际角 `arm_q` 274 步（`observe 180` 含初始折叠 `q_home` 展开的 J2/J3 越界与 J4 越界、`preopen 12`、`transit 82`；后续 `pregrasp/approach/close/micro_lift/extract/post_lift/hold` 共 2,068 步全为 0）与指令 `arm_target` 268 步（`observe 256`、`preopen 12`）。
  - **实验侧左右斜视备选（不改公共表、不钳位 J4、不复用历史图）**：经有界 5-DoF 光学受限 IK 在舒适限位内求得左右各 3 个全路径无碰备选，其中最近原视角方案 `left_oblique_comfort_alt_1` / `right_oblique_comfort_alt_1` 相机中心偏移仅 **`1.9 / 2.6 mm`**、视轴角差 **`8.9° / 8.95°`**、横滚 **`-0.61° / -0.22°`**、舒适最小裕度 `3.00°`、35 cm 与 30 cm 压力层静态净空 `100.05–144.05 mm`，且与 `SV_front_mid` **双向直连过渡无碰**（35 cm 路径净空 `17.4 / 25.6 mm`，全路径满足舒适软限位）。真实前景遮挡与成像可见性列为未测项。
  - **`C06 SV_front_mid` 单视合法起点验证（零左斜视混入，经 15H 绑定回验）**：单视预测点云 `24,473` 点，起点 `q_view_actual` 舒适最小裕度 `20.114°`（`start_blk=0`）。`offcenter_analytical` 因单视拟合直径 `80.91 mm > 80.0 mm` **停于 L1（`2 -> 0`）**；`edgegrasp_std`（全新推理 `ckpt-180`，`200 -> 200 -> 117 -> 16 -> 4` 冻结，宽 `33.55–34.93 mm`）中 `edgegrasp_std_0038` 在 `cuboid_plus_target_proxy`、`b1_curobo_hybrid`、`b2_nvblox_hybrid` 三类场景下均达成 **`ik=1/4, plan_ok=1/4`**（61 航点，末端误差 `0.005 mm / 0.000°`，碰撞代价 `0.0`；球心严格观测覆盖约 `19.2–19.3%`，其余为图内未知或越界）。
- **边界与未测项**：本轮全为离线 CPU/GPU 校验与预抓位轨迹核验，**未执行** Isaac Sim 渲染与仿真、真实前景遮挡验证、直线接近/闭合/货架抽出、物理执行、模型训练、实机控制及机械臂自遮挡掩膜过滤；物理执行字段全部留空；`shelf_scenarios.py`、`grasp_planner.py`、根目录四份长期文档与全部冻结核心资产均未修改。

## 问题、对照与判据

承接[上轮独立复核](../../../reviews/2026-12/20261224_0930_exp15def_pregrasp_limits.md)与[本轮任务书](../../../handoffs/2026-12/20261224_0930_gemini_exp15_view_gate.md)，回答三个平台基础设施问题：

1. **观察姿态与规划起点限位一致性（15G）**：旧观察与规划链路各处为何出现舒适限位分歧？不改公共表、不钳位 J4 时是否存在舒适限位内斜视备选？去除超限左斜视后，C06 在合法正视 `SV_front_mid` 单视下停在何处？
2. **感知失败不误删障碍（15H）**：候选生成与双建图后端能否共用同一套零 `assert`、带输入指纹绑定的逐帧判定，对 29/30 点、错帧号、`oracle`、缺元数据、坏形状、全坏深度、双视一帧失败、多视身份冲突与跨进程篡改全部闭环拦截？
3. **未知体素不污染距离与动态语义分离（15I）**：CPU 严格全非零权重角点插值能否杜绝 `+10 m` 哨兵污染？cuRobo GPU 默认/保守两模式在未知边界到底如何响应？15F 移走障碍后能否将历史观测、当前有效证据与后端距离场/规划器碰撞严格分层报告？

## 配置、版本、数据划分与预算

- **基线与改动范围**：Git 分支 `research/active-view-ppo`，HEAD 维持 `6839a1d`（零 Git 写操作）。改动仅限本轮新增的 `perception/segmenters/`、`perception/mappers/`、`planning/curobo/esdf_scene_adapter.py`、`launch/experiments/exp15_rgbd_mapping/`、`tests/perception/test_exp15_segmenters_mappers_and_scene_cache.py` 与本报告/索引。`shelf_scenarios.py`、`grasp_planner.py`（SHA-256 `d15dd1e83f98a59c...`）、根目录四份长期研究文档、冻结控制器/执行器/资产与 `third_party/` 均未改动。改前 27 份源码快照保存在本次运行目录 `pre_edit_snapshot/`。
- **主机与隔离环境**：单卡 NVIDIA GeForce RTX 2060（6,144 MiB，实验前空闲 5,639 MiB），所有 GPU 进程严格串行，不修改既有环境、不下载新权重：基础 Python（15G-1/2/3a、15H、26 项单测）、`env_edgegrasp`（15G-3b 全新 `ckpt-180` 推理）、`env_curobo`（15I GPU 探针、15F B1 & verify、15G-3c B1 & 规划）、`env_nvblox`（15F B2、15G-3c B2）。
- **只读历史输入**：`20261223_141637_rgbd_mapping/`（228 项）、`20261224_073218_exp15def_offline_verify/`（124 项）、`20261224_092720_codex_review_def/`（36 项，含只读反例 `fixture`）、`obs_replay_v1`、`m2b1_obs_cache_17`、`continuous_c02_steps.jsonl`。所有新产物写入全新目录 `generated/experiments/exp15_rgbd_mapping/20261224_094200_exp15ghi_view_gate_interp/`。

## 样本、分母、结果与异常

### 1. 15G 观察限位审计、实验侧斜视备选与 C06 单视验证

- **全链路限位检查差异源码依据**：
  - `mobile_manipulator/tasks/shelf_scenarios.py:26-32`：公共 5 观察表无在线舒适断言，`SV_left/right_oblique` 的 `J4 = ±1.15 rad (±65.89°)` 超舒适 `±60°`（正视 3 姿态均合法，裕度 `16.08°–29.35°`）；
  - `mobile_manipulator/tasks/mobile_active_actions.py:423-434, 470-481`：`canonical_init` / `canonical_fallback` 仅查 `UsdCollisionValidator.check_path` 静态碰撞、绕过舒适限位；仅 `adaptive_ik`（L448-451）经 `FastConstrainedIK` 锁死舒适限位；
  - `mobile_manipulator/sim/runtime.py:187` + `sim/commands.py:59` + `control/arm_target.py:27-33`：执行层仅按 USD/URDF 硬件机械限位校验；
  - `mobile_manipulator/config/values/arm.yaml:3` + `planning/self_grasp_planner.py:224-229` + `planning/curobo/grasp_planner.py:598-629`：`q_home` 折叠态本身 `J2=-94.0° / J3=-2.6°` 超舒适限位；`GraspPlanner6D` 不拦截超限 `current_q` 直接插值至 `q_transit`；`CuRoboGraspPlanner` 对超限起点自动走 `used_home_unfold`；
  - `mobile_manipulator/planning/curobo/esdf_scene_adapter.py:693-714`：新混合适配器默认 `enforce_start_limits=True`，严格按舒适限位拦截。
- **历史数据分阶段复核（容差 `1e-4 rad`，旧数据保留原标签，超限帧仅作视觉诊断、禁止作规划起点）**：
  - `exp04 obs_replay_v1`（20 帧）：`SV_front_mid` **10/10 舒适与硬限位均通过**；`SV_left_oblique` **10/10 仅 J4 超舒适限位（实测 `-65.72°`），URDF 硬限位 10/10 通过**。
  - `exp13 continuous_c02_steps.jsonl`（2,978 步）：**URDF 硬限位全程 `0` 步越界**；舒适软限位越界集中在 `observe`（`arm_q 180/526` 含 `J2 96, J3 112, J4 68`；`arm_target 256/526` 全为 `J4`）、`preopen`（`12/12` 全为 `J4`）与 `transit`（`arm_q 82/372` 全为 `J4`；`arm_target 0/372`），后续 7 个阶段（`pregrasp` 至 `hold`，共 2,068 步）实际角与指令均为 **0 步越界**。
- **实验侧左右斜视舒适备选（有界 5-DoF 光学受限 IK，不改公共表、不钳位 J4、不挪图）**：

| 备选编号（站位 `0.32 m`；同步复核 `exp04 0.28 m`） | 关节角（deg） | 舒适 / 硬限位最小余量 | 相机偏移 / 视轴角差 / 横滚 | 工作区投影 / 中心像素 | 静态净空 35cm / exp04 / 30cm | `SV_front_mid` 双向过渡（35cm / exp04） |
|---|---|---:|---|---|---:|---|
| `left_oblique_comfort_alt_1` | `[55.29, -7.73, -82.67, -57.00, 91.98, 91.53]` | `3.00° / 88.03°` | `1.9 mm / 8.90° / -0.61°` | `0.38 / (404, 19)` | `107.5 / 143.1 / 107.5 mm` | 双向直连（`17.4 / 41.8 mm`，全舒适） |
| `left_oblique_comfort_alt_2` | `[30.18, -30.97, -63.77, -54.00, 63.78, 11.05]` | `6.00° / 74.77°` | `104.4 mm / 10.75° / +46.68°` | `0.43 / (494, 208)` | `105.9 / 127.1 / 70.6 mm` | 双向直连（`68.7 / 90.8 mm`，全舒适） |
| `left_oblique_comfort_alt_3` | `[12.15, -48.53, -47.02, -50.00, 40.25, -4.34]` | `10.00° / 58.02°` | `189.0 mm / 16.38° / +53.31°` | `0.59 / (376, 188)` | `123.1 / 142.3 / 97.8 mm` | 双向直连（`77.9 / 90.8 mm`，全舒适） |
| `right_oblique_comfort_alt_1` | `[-54.03, -7.23, -85.22, +57.00, 91.62, -87.88]` | `3.00° / 88.39°` | `2.6 mm / 8.95° / -0.22°` | `0.40 / (322, 46)` | `117.2 / 144.1 / 100.1 mm` | 双向直连（`25.6 / 42.3 mm`，全舒适） |
| `right_oblique_comfort_alt_2` | `[-51.83, -18.51, -72.98, +57.00, 82.14, -90.28]` | `3.00° / 83.98°` | `45.5 mm / 11.35° / +5.98°` | `0.39 / (324, 47)` | `138.2 / 160.6 / 107.6 mm` | 双向直连（`31.8 / 51.1 mm`，全舒适） |
| `right_oblique_comfort_alt_3` | `[-9.51, -60.75, -31.98, +50.00, 30.79, 6.77]` | `10.00° / 42.98°` | `175.0 mm / 21.88° / -55.87°` | `0.67 / (294, 188)` | `166.0 / 186.4 / 131.9 mm` | 双向直连（`77.9 / 89.4 mm`，全舒适） |

> 对比：原 `SV_left/right_oblique` 工作区投影覆盖约 `0.67 / 0.66`，`alt_1` 在保持 `1.9–2.6 mm` 近原相机位置与近零横滚时中心点偏图像上沿（`v=19 / 46 px`），`alt_2/3` 以增加位移/滚转换取更高关节余量（`6°–10°`）与更大覆盖；真实物体前景遮挡可见性需后续在仿真渲染中实测，本轮列为未测。

- **`C06 SV_front_mid` 单视合法起点验证（`24,473` 预测点，零左斜视混入，起点舒适最小裕度 `20.114°`）**：
  - `offcenter_analytical`：`2 -> 0`（单视拟合直径 `80.91 mm > 80.0 mm`），**停于 L1**；
  - `edgegrasp_std`（全新推理 `ckpt-180`，`200 -> 200 -> 117 -> 16 -> 4` 冻结，宽 `33.55–34.93 mm`，预开 `57.45–58.83 mm`）：
    - `cuboid_plus_target_proxy`：**`IK 1/4，规划 1/4`**（`edgegrasp_std_0038`，61 航点，`0.005 mm / 0.000°`，`min_cuboid = 33.06 mm`）；
    - `b1_curobo_hybrid`（10 mm 单视，58,232 观测体素，15H 绑定校验通过）：**`IK 1/4，规划 1/4`**（`0038`，61 航点，`0.005 mm / 0.000°`，`cost=0.0`，`min_cuboid = 33.13 mm`，球心严格观测 `2,006 / 10,370 = 19.34%`（剔除 363 混入未知角点），球心最小 ESDF 净空 `7.62 mm`，未知/越界 `2,886 / 5,478`）；
    - `b2_nvblox_hybrid`（10 mm 单视，58,065 观测体素，15H 绑定校验通过）：**`IK 1/4，规划 1/4`**（`0038`，61 航点，`0.005 mm / 0.000°`，`cost=0.0`，`min_cuboid = 33.12 mm`，球心严格观测 `1,989 / 10,370 = 19.18%`（剔除 355 混入未知角点），球心最小 ESDF 净空 `8.01 mm`，未知/越界 `2,925 / 5,456`）；其余 3 个冻结候选（`0028/0053/0074`）均停于 IK（`0` 解）。

### 2. 15H 统一感知校验与跨进程输入绑定（`python3 -O`，14/14 通过）

| 检验类别 | 测试对象与入口 | 排除掩膜像素 | 贡献目标点数 | 环境深度保留 | 结果 |
|---|---|---:|---:|---|---|
| 合法输入 + 绑定回验 | 原 15A 合法 `C06` 双视 / `occ_bottle` 单视（`load_15e_map_frame_specs` + 绑定 JSON） | 正常排除 | **37,428 / 21,372** | 是（绑定回验全通过） | PASS |
| 隔离诊断分支 | `occ_bottle_env_neighbor_removed_diag_only` | 仅诊断分支叠加参考邻物 | 隔离 | 主图不含参考掩膜 | PASS |
| 负例基线 | `C01` 漏检、`C10` YOLO26 不支持 / YOLOE 漏检 | `0` | `0` | 是 | PASS |
| 缺证据三标量 | `evaluate_perception_candidate_gate(True, 'detected_single', 30)` | 拒绝（12 项缺失） | `0` | — | PASS |
| Codex 只读 `fixture` | 29px C06 首帧 + 错帧号/`oracle` 瓶子（直过 `load_15e_map_frame_specs`） | `0 / 0 / 0` | `0` | 是 | PASS |
| 29 点 & 双视一帧失败 | C06 首帧截 29 有效点、次帧正常 | 首 `0` / 次正常 | 首 `0` / 次 `12,955` | 双帧均保留 | PASS |
| 30 点边界 | C06 首帧恰 30 有效点 + 完整合法元数据 | `30` | `30`（`phys_sub=False`） | 是 | PASS |
| 错帧号 / `oracle` / 缺元数据 / 坏形状 | 独立变异副本直过真实地图入口（5 项） | 全部 `0` | 全部 `0` | 全部保留 | PASS |
| 全坏深度 | 全 0 / 全 NaN / `valid_depth=False` | 全部 `0` | 全部 `0` | 原帧可信（0 有效 px） | PASS |
| 不可信原帧 | 深度与 `valid_depth` 形状不符 / `fx <= 0` | `0` | `0` | **整帧拒入建图** | PASS |
| 多视身份冲突 | C06 次帧掩膜移至 `y <= -0.22 m`（质心距 `520.5 mm`，AABB 间隙 `252.4 mm`） | 双帧均 `0` | 双帧均 `0` | 保留（停止跨实例融合） | PASS |
| 跨进程绑定篡改 | 篡改磁盘掩膜 / 伪造 C10 `allow_target_exclusion_from_env=True` | 抛 `ValueError` | — | 拒绝 | PASS |

### 3. 15I 边界插值修复、GPU 碰撞实测、0034 复算与 15F 三层动态语义

- **B2 瓶子主图关键边界探针（CPU 严格全角点 vs cuRobo GPU 默认/保守两模式）**：

| 探针位置（体素索引） | CPU 严格可靠距离 / 原始三线性 | CPU 非零权重观测角点 | GPU 默认模式 (`+10 m` 哨兵, `r=20mm, act=0`) | GPU 保守模式 (`-5 mm`, `r=20mm, act=0`) |
|---|---|---:|---|---|
| `(27, 45, 6)`（已知内部，零权重邻角未知） | **`-14.1421 mm`** / `-14.1421 mm` (`rel=True`) | `1 / 1` | `col=True, cost=34.126 mm` (`sdf=-14.126`) | `col=True, cost=34.145 mm` (`sdf=-14.145`) |
| **`(27.25, 45, 6)`（偏移 2.5mm，正权重 0.25 未知）** | **`None/NaN`** / `+2489.3935 mm` (`rel=False, near=True`) | `1 / 2` | **`col=False, cost=0.000 mm`（实锤漏碰，r=30mm+act=8mm 亦为 0）** | `col=True, cost=31.859 mm` (`sdf=-11.859`) |
| `(27.50, 45, 6)`（偏移 5.0mm） | `None/NaN` / `+4992.9290 mm` (`rel=False`) | `1 / 2` | `col=False, cost=0.000 mm` | `col=True, cost=29.573 mm` (`sdf=-9.573`) |
| `(28, 45, 6)`（纯未知格点） | `None/NaN` / `+10000.0 mm` (`rel=False`) | `0 / 1` | `col=False, cost=0.000 mm` | `col=True, cost=25.001 mm` (`sdf=-5.001`) |
| 棱上 `(27, 45.25, 6)` / 面上 `(27, 45.25, 6.25)` | **`-13.1066` / `-11.7050 mm`** (`rel=True`) | `2/2` / `4/4` | `col=True` (`33.090` / `31.707 mm`) | `col=True` (`33.109` / `31.707 mm`) |
| 图内纯已知近表面 / 自由空间 | `-158.9271` / `+72.5000 mm` (`rel=True`) | `8/8` / `8/8` | `col=True` / `col=False` | `col=True` / `col=False` |
| 图外 `(-0.25, 45, 6)` / `(79.5, 79.5, 59.5)` | `None` / `None` (`in_bounds=False`) | `0 / 0` | `col=False`（图外默认大值） | `col=False`（图外默认大值） |

> 同位置对照：B1 默认模式（乐观 EDT，非 `+10 m` 突变）在 `(27.25,45,6)` 给出 GPU `sdf=+2.501 mm`、`r=20 mm` 碰撞代价 `17.499 mm`，无哨兵爆炸，但对远离已知障碍的纯未知空间仍呈乐观正距离。

- **旧 `0034` 两条轨迹严格复算（仅覆盖球心，总计 `81 × 170 = 13,770` 次球心查询）**：
  - `b1_curobo_hybrid`：原最近体素观测 `1,622` -> 严格全非零权重角点观测 **`1,343`（9.75%，剔除 279 次）**，严格球心最小 ESDF 净空 **`7.8663 mm`**，图内未知 `6,955` / 越界 `5,472`，GPU 默认 ESDF 碰撞 `0/81` 航点、保守模式 `81/81` 航点。
  - `b2_nvblox_hybrid`：原最近体素观测 `1,620` -> 严格全非零权重角点观测 **`1,371`（9.96%，剔除 249 次）**，严格球心最小 ESDF 净空 **`17.3784 mm`**，图内未知 `6,927` / 越界 `5,472`，GPU 默认 ESDF 碰撞 `0/81` 航点、保守模式 `81/81` 航点。
- **15F 动态语义三层分列（`exp15f_fixed_scene`，未调衰减，`S3` 移走盒体喂 2 帧背景后）**：

| 后端 | 第一层：辅助掩膜（历史重叠 / 当前重叠 / `S3` vs `ref_S3` 当前表面带差 / 无深度不变） | 第二层：后端 ESDF 距离场（`S3` vs `ref_S3` 最大差 / `S3` vs `S2` 最大差 / 盒区 `<=20mm` 格数） | 第三层：规划器 GPU 碰撞（`auto==force` / `S3` 箱前碰撞与代价 / `C3` 无深度保障） |
|---|---|---|---|
| **B1 (`curobo_v2_mapper`, 默认无衰减)** | 历史 `1,176` / **当前 `0`**（1,176 格全转 `current_free`） / **差 `0` 格** / `C3 & S4` 全不变 | **最大差 `400.1465 mm`** / 相对 `S2` 差 **`0.0 mm`** / 盒区 `576` 格残留（**未清除**） | **11/11 一致** / **`col=True (20.0 mm)`** / `C3` 保障 |
| **B2 (`nvblox_torch`, 默认)** | 历史 `1,176` / **当前 `0`**（1,176 格全转 `current_free`） / **差 `0` 格** / `C3 & S4` 全不变 | **最大差 `0.0000 mm`** / 相对 `S2` 差 `400.0 mm` / 盒区 `0` 格残留（**已清除**） | **11/11 一致** / **`col=False (0.0 mm)`** / `C3` 保障 |

## 复现命令与原始证据

- 完整复现命令见 [COMMAND.md](../../../../launch/experiments/exp15_rgbd_mapping/COMMAND.md)（新增第 6 节 15G / 15H / 15I 独立复现步骤）。
- 本轮全新原始产物目录（Git 忽略）：`generated/experiments/exp15_rgbd_mapping/20261224_094200_exp15ghi_view_gate_interp/`
  - `pre_edit_snapshot/`（27 份改前源码快照与 `pre_edit_manifest.sha256`）与 `changed_files_manifest.json`；
  - `15h/`：`15h_unified_input_report.json`、`bound_perception_decisions_valid.json`；
  - `15i/`：`15i_interp_and_gpu_probe_report.json`；
  - `15f/`：`b1_curobo/b1_dynamic_report.json`、`b2_nvblox/b2_dynamic_report.json`、`15f_planner_verify_report.json` 及全部阶段 v3 网格 `.npz/.meta.json`；
  - `15g/`：`15g_limits_and_oblique_report.json`、`c06_front_mid_1view/`（含 `15g_c06_prepare_summary.json`、`bound_perception_decisions.json`、`15e_edgegrasp_summary.json`、`frozen_candidates.json`、`maps/{b1_curobo,b2_nvblox}/`、`15g_c06_planning_report.json`、`trajectories/`）；
  - `logs/`（含 `unit_tests_26.log` `-O` 模式 26/26 OK 及全部运行日志）与 `manifest.sha256`。

## 复核状态与遗留问题

- **状态**：`待复核`（等待 Codex 独立复核）。
- **尚未验证项与明确限制**：
  1. **GPU 未知边界安全限制（最高优先级）**：cuRobo V2 GPU `VoxelGrid` 无未知掩膜通道，B2 默认模式在已知障碍与未知交界 1 体素带内存在 `+10 m` 哨兵三线性漏碰反例，保守模式则会大面积阻断未知区运动；在解决未知边界安全机制（例如评估局部 1-Lipschitz 填充与严格球体积/全臂覆盖闸门，或改用多视角消除关键走廊未知）前，禁止由默认模式 GPU 零代价宣称可执行；
  2. **实验侧斜视备选的成像可见性未测**：`15G-2` 仅在离线静态货架几何上验证了限位、碰撞与针孔工作区投影，未在 Isaac Sim 中渲染检验挡板/邻物真实前景遮挡；
  3. **后端选型与衰减策略未定**：B1 在默认无衰减下仅辅助当前掩膜更新而后端距离场残留旧障碍，若后续用于动态场景需另行评测衰减或清区机制；B2 需解决跨进程桥接与未知边界哨兵问题；
  4. **下游闭环未测**：直线接近、闭合夹持、货架抽出、Isaac Sim 物理执行、实机验证与机械臂本体自遮挡过滤均未在本轮执行。
