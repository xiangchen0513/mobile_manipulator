# 移动机械臂主动感知与构型优化抓取 —— 课题平台推进总账

> **课题定位**：面向受限操作环境（受限货架 / 桌边杂物半封闭空间）的眼在手上移动机械臂（xArm6 + 平行夹爪 + 腕部 RealSense D435 + 平面移动底盘），围绕核心科学概念 **抓取可执行性（Grasp Executability）**，研究**给定目标物体类别（单实例）下的抓取可执行性学习评价，以及面向可执行性提升的主动感知、底盘局部重定位与抓取构型协同决策**（保留开题题目《受限操作环境下移动机械臂自主抓取方法研究》，内部主线聚焦《受限环境下移动机械臂主动感知与抓取协同决策方法研究》）。
>
> **毕业约束与研究边界（2026-12-16 正式收敛）**：
> - 剩余周期约 1 年，优先保证高质量硕士毕业论文与实验可信度（以仿真为主，实车验证视进度推进）；以协同决策机制创新为主、学习方法（监督学习评价 + 强化学习决策）为工具；泛化要求**保同物体新布局/新深度/新遮挡、争同类别新实例**（不研究未知类别开放集）；**场景定位为：受限货架（场景 B，含可配置侧壁/背板与 S1–S7 七类典型受限工况）作为核心主验证平台，开放桌面（场景 A）保留为工程开发与基础对照**。
> - **显式信息假设**：假设机器人已抵达预设操作区域，**机器人底盘局部位姿、机械臂关节状态、相机内外参、手眼标定及已知静态环境结构已知**；**动态目标物体与动态障碍物的真实三维位姿与几何未知**（在线严禁读取）。**暂不研究** SLAM、定位优化、实车停车误差、视觉与激光融合定位、ICP 配准或定位网络（亦不混入 0 像素盲搜 / 灵巧手 / 推挤重排 / VLA 大模型）。
> - **硬件约束**：单卡 8 GB 显存（RTX 3070 Ti）仿真训练；实车无独显 Intel NUC 推理；腕部相机为 **RealSense D435**（无内置 IMU；仿真针孔相机采用方形像素居中主点近似 `fx=fy=610.507, cx=320, cy=240`，实车标定 `fx=610.180, fy=610.833, cx=314.694, cy=247.336`）；实车底盘定位采用 **MID360 + 独立 WIT IMU + Cartographer**（无轮式里程计）。

---

## 一、总里程碑进度表（严格区分：已完成 / 拟定方案 / 待验证假设）

| 里程碑 | 独立实验目录 (`exp_id`) | 核心目标与交付物 | 状态 | 对应实验结论文档 |
| :--- | :--- | :--- | :---: | :--- |
| **M0** | `exp01_stage1_fixed_base` | 固定底盘 50 cm 桌面 + 4 类遮挡 + 舒适肘上软限位 + 离散 PPO 闭环与 12 局真物理验收 | **已完成 ✓** | [20261212_1210_ppo_4096_report.md](experiments/exp01_stage1_fixed_base/20261212_1210_ppo_4096_report.md) |
| **M1** | `exp02_rm4d_comfort_map` | 离线构建 xArm6 舒适约束扩展可操作度 **RM4D**（0°–90° 全角度）+ 50 cm 桌沿包络 + 源码 Bug 修复与勘误 | **已完成 ✓** | [20261213_1422_xarm6_comfort_rm4d_report.md](experiments/exp02_rm4d_comfort_map/20261213_1422_xarm6_comfort_rm4d_report.md) |
| **M1.5** | `exp02_5_rm4d_diagnostics` | RM4D 误差边界（P0）、4 cm vs 2 cm 分辨率权衡、20 万已知解反向查询、Top-K 保留率与三层公平消融 | **已完成 ✓** | [20261215_1341_m1_5_diagnostics_report.md](experiments/exp02_rm4d_comfort_map/20261215_1341_m1_5_diagnostics_report.md) |
| **M2A** | `exp03a_multiangle_physics_grasp` | 基于已知几何（纸盒/罐头/水瓶）打通多形状多方向（顶/斜/侧抓）真实 PhysX 抓取后端、真实 USD 碰撞校验与 7 层失败漏斗（真实归档 11/17） | **已完成 ✓** | [20261215_2047_exp03a_report.md](experiments/exp03a_multiangle_physics_grasp/20261215_2047_exp03a_report.md) |
| **M2A.5** | `exp03a5_shelf_reachability` | 纯 CPU 货架可达性扫描（净空 25–45 cm × 深度 6–36 cm × 倾角/方位）+ 货架微抬抽出轨迹（含闭合指宽与被抓物扫掠）+ 35 cm 货架 14 组预设用例与严格 3D 包络抽出复核 | **已完成 ✓** | [20261215_2155_exp03a5_shelf_report.md](experiments/exp03a5_shelf_reachability/20261215_2155_exp03a5_shelf_report.md) |
| **M2B** | `exp03b_observed_grasp_candidates` | **全部完成（M2B-1 ✓ / M2B-2 ✓ / M2B-3 ✓）**：<br>• `M2B-1`（理想掩膜 + 真实深度，零真值隔离 + 互斥三态 + 局部宽度 + 17 组缓存与复核，已提交 `7920370` ✓）；<br>• `M2B-2`（参数化深度/掩膜/联合退化 476 组离线矩阵 + 26 组预设代表性 PhysX + 6 组边界探针 + `flip_180` 修正与特征白名单隔离，已提交 `81e167d` ✓）；<br>• `M2B-3`（统一可插拔 `BaseSegmenter` 接口 + 纯 PyTorch `LiteSegUNet` 独立 180 帧随机化训练 + 17 帧未见缓存一次性接口测试 `mIoU=0.892 / Top1GT=14/17 / 73.1 ms CPU` + 6 组真实 PhysX 闭环含遮挡/偏色光照/缺席拒识，已完成 ✓） | **已完成 ✓** | [20261215_2300_exp03b1_report.md](experiments/exp03b_observed_grasp_candidates/20261215_2300_exp03b1_report.md)<br>[20261216_1400_exp03b2_noise_report.md](experiments/exp03b_observed_grasp_candidates/20261216_1400_exp03b2_noise_report.md)<br>[20261216_1510_exp03b3_segmenter_report.md](experiments/exp03b_observed_grasp_candidates/20261216_1510_exp03b3_segmenter_report.md) |
| **M2C** | `exp03c_occlusion_fusion_maps` | **已完成 ✓**：独立一体化同色货架（`exp03c_shelf35` / `exp03c_shelf30`，含侧壁/背板、8 实例物体库含复合瓶肩水瓶、闲置物体全移出视野）+ 固定局部 `task_frame` 与首版 `IdealSimBasePoseProvider` + 静止底盘 FK 多视角融合、目标局部 `50×50×50 cm @ 10 mm` 3D 栅格（含 3D 自由空间雕刻）与 `32×32` 2.5D BEV + `target_found=False` 续观语义 + S1–S7 离线分级、配对噪声消融、真物理闭环与 Ch.3 正式数据集启动（首批 366 候选、14 执行：`8` 胜 / `6` 负，0 碰撞） | **已完成 ✓** | [20261216_1610_exp03c_multiview_fusion_report.md](experiments/exp03c_occlusion_fusion_maps/20261216_1610_exp03c_multiview_fusion_report.md) |
| **M2D** | `exp03d_mobile_joint_greedy` | **下一步**：**开放底盘连续移动，通过 `BasePoseProvider` 理想相对位姿变换统一多视角坐标（固定底盘作为核心对照保留；移后清空精细地图重观察与定位噪声留作后期可选消融/鲁棒性测试，暂不训练无定位版本）** + 动态候选动作 + 同候选联合贪心基线、机械臂多角度自由度 vs 底盘移动增量消融、多顺序决策诊断与 Ch.3 正式数据集扩充 | 拟定方案（下一步） | — |
| **M3** | `exp04_scene_b_mobile_rl` | **研究内容一（学习型抓取可执行性评价 MLP：$P_\phi(\text{Success}\mid s_t, g_i)$）+ 研究内容二（动态候选动作 + 共享评分网络 Masked PPO 协同决策，可选后续扩展连续姿态残差修正）**，混合难度场景训练与诊断 | 拟定方案 | — |
| **M4** | `exp05_baselines_and_ablations` | 受限货架（主实验）+ 开放桌面（对照）四象限配对测试集、多种子基线对比与消融实验 | 拟定方案 | — |
| **M5** | `exp06_sim2real_validation` | 进阶目标：实车 D435/手眼/Cartographer 漂移/NUC 延迟标定与简化真机闭环（视进度决定） | 进阶目标 | — |

---

## 二、已验证事实 vs 拟采用路线 vs 待验证假设（严格区分）

### 1. 已验证事实（仓库源码 + 实测证据）
- **M2C（`exp03c` 独立一体化同色货架、局部多视角 FK 融合与 Ch.3 正式数据集启动）**：
  - 新建独立一体化浅灰同色货架（[unified_shelf_scene.py](../../mobile_manipulator/scene/unified_shelf_scene.py)，`exp03c_shelf35` 主层 / `exp03c_shelf30` 压力层，单源 `static_box_specs()` 同时驱动 USD 与碰撞校验，保留旧桌面与 M2A.5 临时货架不动）及 8 实例物体库（含 5 段复合刚体带瓶肩水瓶 [shouldered_bottle.usda](../../description/objects/shouldered_bottle.usda) 与同类新实例 `bottle_slim / box_tall / can_wide`，非激活物体全停放于 `x=-2.50 m` 视锥外）；
  - 建立 `TaskFrame` + `IdealSimBasePoseProvider`（[task_frame.py](../../mobile_manipulator/perception/task_frame.py)）与静止底盘 FK 多视角融合双轨空间表达（[multiview_fusion.py](../../mobile_manipulator/perception/multiview_fusion.py)：`50×50×50 cm @ 10 mm` 互斥三态 3D 栅格 + **3D 自由空间雕刻 Free-Space Carving** + `32×32` 6 通道 BEV + 静态货架顶板预算预筛），严格落地 `target_found=False` 仅禁当前抓取不终止任务与机器人相对特征（无世界绝对坐标）；
  - 构建 10 组 S1–S7 受限工况（[shelf_scenarios.py](../../mobile_manipulator/tasks/shelf_scenarios.py)）与 5 组 35/30 cm 双层无碰视角（水平视差 `57 cm`）；全 10 组缓存纯 CPU 配对消融证实：`N0_clean` 下静止可行 S1–S5 Top-1 GT 由 **`62.5% (1V) -> 87.5% (2V) -> 100.0% (3V, 8/8)`**，`FP|Plan` 由 **`28.6% -> 0.0%`**，中心/宽度误差均值降至 **`0.81 / 2.29 mm`**，未知空间由 `65.8% -> 41.7%`；`N3_moderate`（30 组）下 2-View 将通过率由 `66.7% -> 83.3%`、`FP|Plan` 由 `27.3% -> 4.8%`（3-View 压至 `0.0%`，同时定量暴露噪声下固定盲目多观的过度保守代价，支撑第四章自主停观决策）；
  - 真实 PhysX 闭环验证了 `S1a / S1b / S2a / S2b / S3b(30cm) / S4` 严格 3D 包络无碰抽出（悬停净空 `+27.1..+37.6 mm`）、`S2a` 直接配对实证（1-View 夹空失败 -> 3-View `+33.7 mm` 成功）、`S6` View 1 未检出续观找回、`S7` 0 碰撞拒止；首批第三章正式数据集落盘 **366 条候选**（14 条真实 PhysX 执行：**8 胜 / 6 负**，0 物理碰撞；352 条未执行全为 `None`，100% 通过白名单与无世界坐标审计），带瓶肩水瓶自然产出高价值物理滑脱负样本。
- **M2B-3（`exp03b` 统一轻量语义分割接口与小规模真物理闭环验证）**：
  - 建立统一可插拔 2D 分割接口 [segmenter.py](../../mobile_manipulator/perception/segmenter.py)（`segmenter.predict(rgb, target_class)` -> `target_mask / obstacle_mask / target_confidence / target_found / segmentation_metadata`，提供 `OracleSegmenter / DegradedSegmenter / SemanticSegmenter / InstanceSegmenter` 扩展位），几何家族先验严格由 `target_class_to_shape_family(target_class)` 映射，在线禁止读取场景真值，并在特征白名单新增纯在线可观测字段 `seg_target_confidence`；
  - 独立采集 180 帧颜色/位置/视角/光照随机化合成帧（`100` 桌面 + `80` 35 cm 货架，151 训练 / 29 内部验证，零接触 17 帧历史缓存），用现有 PyTorch 环境训练超轻量 `LiteSegUNet`（343.6K 参数，内部验证 `val_fg_mIoU=0.7124`，纯 CPU 推理 `63.3 ms/帧`）；
  - 未参与训练的 17 帧 M2B-1 缓存一次性离线接口测试（纯 CPU）：目标检出 `17/17`，Target IoU 均值/中位 **`0.8922 / 0.9454`**，4 组真实遮挡帧 Obstacle IoU 均值 **`0.9220`**，缺席类别严格拒识率 **`19/20 (95.0%)`**，CPU 推理 `73.1 ms/帧`，下游零真值中心误差均值/中位 `4.71 / 1.60 mm`，Top-1 离线真值复核 **`14/17 (82.4%)`**（Oracle 对照 `16/17`）；
  - 6 组小规模真实 PhysX 视觉闭环（零真值在线规划）：目标存在 5 组通过 **`4/5`**（执行条件成功率 `4/4`，0 物理碰撞），含偏色+暗斜光照水瓶 `PHYS_PASS`（`tIoU=0.984`）、前置罐头遮挡水瓶 `PHYS_PASS`（`tIoU=0.980 / oIoU=0.901`）、35 cm 货架水瓶与罐头遮挡纸盒双双严格 3D 包络抽出通过（悬停净空 `+28.9 / +19.6 mm`）；目标缺席负例 `L4` 正确触发 `L0_target_not_found`（0 动臂）；旧木桌高位俯视棕色纸盒 `L1` 诚实暴露低对比度 `tIoU=0.521` 并被规划安全拦截；80 条候选记录 `100%` 通过白名单与未执行 `None` 标签审计。
- **M0**：`SimulationRuntime` 独立无 GUI 闭环与 1.5 s 夹爪建力跑通；阶段一固定底盘 PPO 4096 步收敛至 97%，12 局真物理 `12/12` 成功（仅为初步工程验证，不作为论文最终泛化统计）。
- **M2B-2（`exp03b` 参数化深度噪声与 2D 掩膜退化配对实验，含独立复核修正）**：
  - Stage 1（复用 `m2b1_obs_cache_17` 476 组纯 CPU 严格配对矩阵：`N0_clean` + `N1/N2/N3 × mild/moderate/hard × 3 seeds`）：证实**深度噪声主导退化、联合退化放大风险**——`N2_hard`（`mIoU=0.678`）保持 `Top1GT=90.2%`，而 `N1_hard` 降至 `58.8%`（`FP|Plan=25.0%`），`N3_hard` 宽度误差翻倍至 `7.9 mm`、`FP|Plan` 飙升至 **`28.9%`**；
  - 任务等权（7 基础任务配对）视角分析证实：中等联合退化 `N3_moderate` 下高位/侧斜视角与低平/遮挡视角 Top-1 离线几何通过率分别为 **`95.2%` 与 `71.4%`（差距 `23.8 pp`）**，且收益集中于 7 个基础任务中的 3 个受限/遮挡任务（`occ_box +66.7 pp`、`shf_box15 +66.7 pp`、`occ_bottle +33.3 pp`）；
  - Stage 2A（**预设代表性验证集 26 组**：Top-1 `19/20`［货架 `7/8`、桌面 `12/12`］，分层采样 `6/6`［其中 `5` 组实际执行非首选候选］）+ Stage 2B（6 组离线几何假阳性边界探针：重采后 4 组仍为离线几何复核失败，其中 `1/4` 真实物理失败）：清晰区分离线几何复核失败与真实物理执行失败——35 cm 货架低平视角在 `N2_moderate` 下虽 `gtOK=True` 仍发生真实 `PHYS_FAIL@L7`（`-0.2 mm` 未完全出界），高重心水瓶在 `N3_hard` 边界探针中发生真实 `PHYS_FAIL@L5`（碰飞 `152.8 mm`）；
  - 独立复核修正落地：① 修正夹爪 `180°` 翻转（D435 支架 `+80.4 mm` 非对称）导致的掌部净空与三态可见性偏差（复现 232 候选中 8 个变化超 1 mm、3 个未执行转负；按 `allowed_flips` 锁定规划分支并按最终 `plan.flipped_180` 重算，离线重算 0 负净空漏过，受影响 2 组货架水瓶针对性 PhysX 复核 `2/2 PASS`）；② 建立显式在线可观测特征白名单（`OBSERVABLE_CANDIDATE_FEATURE_WHITELIST`），严格隔离 `target_mask_iou / frame_bias_mm / noise_condition / noise_seed` 等实验元数据至顶层 `experiment_metadata`。
- **M2B-1（`exp03b` 理想掩膜 + 真实深度基线，含独立审计修正）**：
  - 彻底打通在线零真值泄漏隔离（`UsdCollisionValidator.from_observed_scene` 仅含离线机器人缓存 + 静态固定结构 + 观测障碍聚类，带运行时防泄漏断言；离线 GT 评测已拆至独立模块 `m2b_offline_eval.py`）；完成逐碰撞对 `q_home` 豁免、预开口超时失败与未执行 `physical_collision=None` 统一；
  - 纯 CPU 单帧几何拟合与连续自适应 6-DoF 候选生成（采用**占用优先互斥三态可见性**、**统一有限指长局部扫掠夹持宽度**与自适应防掌部推挤 TCP——期望净空 5 mm、最大偏移 155 mm、硬筛选 1.0 mm）：感知+拟合+候选均值 `~133–141 ms`，`K=16` 完整规划 `1.55–1.92 s`；
  - 7 个基础任务 × 多视角 = 17 组配对全物理验证（统一退回 `q_home` 解耦起始构型）：历史基线 `17/17` 执行通过（中心误差均值/中位 `3.79 / 1.58 mm`，候选级 `138/272` 通过、`105 L2 / 28 L3 / 1 L4` 拒绝，规划前→后离线 `Recall@1` 由 `64.7%` 提至 `94.1%`，监测物理碰撞 `0`）；审计修正后全 17 组缓存帧离线复核 `136/272` 通过（`tbl_box20_V_side_oblique` 转正 `R@1=1`，`occ_box_V_occ_front` 在真实斜抓宽下安全拒止 `0/16` 而侧斜视角 `2/16` 通过），受影响 11 组针对性 PhysX 复核中 10 组执行 `10/10` 通过、1 组安全规划拒止、0 碰撞，并保存 17 组原始单帧观测缓存供 M2B-2 离线复用；
  - 揭示第三章关键实证动机：即使无额外噪声，人工几何不确定度仍明显低估（如货架低平纸盒实际中心误差 `14.18 mm`、抽出余量跌至 `+1.1 mm`，启发值仅 `4.2 mm` 且判 `geometry_uncertain=False`），保留作为学习型可执行性评价的研究依据。
- **M2A.5（`exp03a5`）**：
  - 纯 CPU 90 单元 × 42 方向货架扫描锁定 **`35 cm` 为核心主研究净空**（固定 11/18、58 候选 vs 移动 14/18、152 候选，最大规划抽出深度达 `30 cm`；`30 cm` 作为高难压力测试层；`0°` 顶抓在 `25–40 cm` 全部货架中为 0%）；
  - 证实固定底盘 `x = 0.50 m` 在全部 5 档净空中 `75°/90°` 完整抽出均为 `0` 个候选，移动底盘呈现非单调距离带（近距后退、深层前进、前障侧移）；`60°/75°` 半水平斜抓是受限货架主力姿态；
  - `35 cm` 货架 14 组预设用例历史运行（`20261215_214550`，保留原样）表现为**预设用例结果一致（14/14）**：7 组预期可行进入真物理执行（旧质心判据 7/7，真实物理碰撞 0），7 组预期不可行全部在规划阶段安全拒绝（4 组 L2 IK 无解 + 3 组 L3 规划碰撞拦截，未动臂）；
  - **严格 3D 姿态几何包络最远点判据复核**（分别检查抽出结束与悬停结束相对 `0.90 m` 净空）：5 组移动底盘用例（`S3b / S4b / S5b / S6b / S7b`）均以 `+14.2 mm` 至 `+42.8 mm` 双向净空完整通过（**5/5**，0 物理碰撞，挡板位移 `0.0 mm`）；2 组固定 `x=0.50` 45° 斜抓用例（`S1` 纸盒悬停 `-5.7 mm`、`S2` 水瓶悬停 `-3.5 mm`）被精准检出未完全出界，根因是 45° 接近时 `xarm_link6` 掌部对物体顶前棱存在 `-14.1/-21.1 mm` 推挤叠加外抬回摆，后续将在 M2B 候选生成中显式约束掌部净空；
  - 核实平行夹爪完全张开外包络宽度为 `151.9 mm`（内开口 `88.0 mm` + 两侧指厚各 `31.93 mm`），并已在 `grasp_executor_6dof.py` 统一打通**自适应预开口单一参数源**、**规划碰撞拦截 vs 真实物理碰撞分离**、以及**候选特征/规划结果/真物理标签（未执行为 `None`）落盘接口**。
- **M2A（`exp03a`）**：
  - 核心 3×3 矩阵（纸盒/罐头/水瓶 × 0°/45°/90°）通过 **8/9**（全部 8 组物理可行构型 100% 稳定抬升 ≥11.3 cm 并悬停 2.0 s，0 碰撞；高水瓶 0° 顶抓诚实失败于 L2 垂向极限）；
  - Part B 移动站位对照 **固定 `0/3` vs RM4D+IK+碰撞选位 `3/3`**（验证站位优化价值，不含连续底盘行驶）；
  - Part C 同一遮挡场景 `0/2` 真实保留（正面直进 `-45.9 mm` 被 L3 拦截；单一 `+35°` 侧抓既在 L3 仅 `+3.4 mm` 擦障，离线复核还暴露 L4 中 `xarm_link5` 与桌板 `-32.9 mm` 重叠）；
  - 通过规划的 11 组真实 PhysX 执行 `L5 → L7` 为 **11/11 (100%)**；确认 `q_home` 下腕部相机前伸 25.6 cm，50 cm 桌沿无碰站位前界为 `base_x ≤ 0.635 m`。
- **M1 + M1.5**：
  - `ComfortRM4D` (`4 cm / 5°`，总内存 `8.11 MiB`，32×32 CPU 查表 `0.28 ms`) 确定作为**快速运动学先验与 Top-K 排序器**；
  - 边界正分格假阳性率达 `52.9%`（外扩约 2 cm），因此**严禁直接将 RM4D 分数当成可达性证明或提交抓取判据**，高分候选必须经由精确受限 IK + 桌板碰撞 + 预抓取精筛；
  - 公平三层消融（50 任务 × 100 站位）证明：相比同支撑域 `Comfort Binary`，连续舒适扩展可操作度将 **Top-1 精确 IK 从 `76%` 提至 `100%`**、**Top-1 桌板无碰+预抓取从 `64%` 提至 `86%`**、并将真实达成最小关节裕度从 **`30.0°` 提至 `48.0°`（+60%）**；
  - 0° 顶抓精确预抓取深度由 `Fixed(0.50)` 的 `1.06 m` 扩至 `Mobile Outside(≤0.666)` 的 `1.22 m (+16 cm)` 与 `Mobile Under-50(≤0.690)` 的 `1.24 m (+18 cm)`；
  - `2 cm / 5°` 在 300 万样本下原始漏检飙升至 `10.8%` 且 Top-1 反而略低于 4 cm（84% vs 86%），确认保留 `4 cm / 5°`。

### 2. 当前拟采用的架构共识（吸收 Gemini + Codex 交叉评审）
- **核心科学概念与两章递进创新**：以**抓取可执行性（Grasp Executability）**统领全文；物理执行顺序分离、底层模块解耦、**高层任务决策联合**。拆分为两个递进核心章节：**第三章（判断当前局面）**——面向局部遮挡的学习型抓取可执行性评价 $P_\phi(\text{Success}\mid s_t, g_i)$；**第四章（改善当前局面）**——可执行性驱动的主动感知与移动抓取协同决策。
- **底盘位姿与坐标系管理（收敛边界）**：
  - M2C 建立固定局部 **`task_frame`** 与 **`BasePoseProvider`**，首版**仅实现仿真理想位姿**；静止底盘多视角点云经机械臂 FK 与相机外参统一至 `task_frame`，M2D 开放底盘移动后叠加底盘相对位姿变换，**不额外引入 ICP 或定位网络**；
  - 主方法训练采用**理想定位**（用于坐标变换、空间地图更新、RM4D 查询与移动代价计算），但策略网络优先输入**机器人相对状态与候选动作特征**，不直接输入世界绝对坐标；
  - 保留**固定底盘**作为核心对照；“移后清空精细空间地图重观察”作为后期可选消融、“注入定位噪声”作为后期可选鲁棒性测试，暂不训练无定位版本。
- **目标未检出语义（M2C 起正式生效）**：`target_found=False` **仅禁止当前立即抓取**，绝不默认终止整个任务，保留继续切换视角观察与移动底盘重定位的决策空间。
- **感知与空间表达**：工作区 2.5D BEV（`32×32`，~3 cm）管高层决策与底盘避障 + 目标周围局部小 3D 栅格（`50×50×50 cm @ 10 mm`）管接近与抽出走廊，严格区分**已知占用 / 已知空闲 / 未知空间**；
- **连续 6-DoF 抓取空间 + 有限动态候选**：物理上允许连续抓取姿态（倾角 $\alpha \in [0^\circ, 90^\circ]$、水平方位角 $\beta$、几何约束 Roll $\gamma$），计算上采用**物体几何约束 + 粗采样初筛 + 局部连续细化**输出有限高潜力动态抓取候选（结合多来源点云拟合：圆柱 + OBB + 局部反跖），同时支持自适应预开口以应对窄通道；并在论文消融中先充分释放机械臂多角度能力再量化底盘移动与学习决策的净增益；
- **受限场景规范（S1–S7）**：从 M2C 起**保留原开放桌面不动，单独新建一体化、颜色一致的独立货架模型**（含底板、顶板、可配置侧壁/背板，不再在旧桌面上加悬空隔板），并将无关闲置物体移出视野；按四维受限（视觉遮挡、操作空间受限、机器人构型受限、信息不确定性）构造 **S1–S7 七类典型场景**（含 S4 可见但通道窄、S5 复合遮挡、S6 最佳观察位与最佳抓取位冲突、S7 真实不可行安全中止），并用离线真值指标（可见比例 $V$、固定可行候选数 $N_{\text{fixed}}$、同候选集移动可行候选数 $N_{\text{mobile}}$）客观刻画任务难度，不以障碍物数量定义难度；
- **M2B+ 候选数据记录纪律**：每个候选独立记录特征向量、规划结果（含规划碰撞拦截标志）与真实物理标签；**凡未进入 PhysX 执行的候选，`executed=False` 且 `physical_grasp_success=None`、`physical_collision=None`**；且在线训练特征严格受显式白名单 `OBSERVABLE_CANDIDATE_FEATURE_WHITELIST` 约束，实验元数据（`target_mask_iou / frame_bias_mm / noise_condition / noise_seed` 等）强制隔离至 `experiment_metadata`。
- **M2B-3 聚焦范围**：M2B-3 仅优先做**轻量真实分割模型接口与小规模闭环可行性验证**（17 组缓存仅用于接口测试），正式 Ch.3 训练数据集留待 M2C 独立一体化货架与丰富物体实例完成后构建，避免在规则几何临时场景上过度投入。
- **高层动作与 RL**：采用 **动态候选动作 + 共享评分网络 Masked PPO**（$z_i = F_\theta(s, f_{a_i})$，候选可动态增删，先由几何生成连续参数候选、策略选择具体候选；后续视实验需要可扩展选中候选后的连续姿态残差修正 $g_{\text{final}} = g_{\text{cand}} \oplus \Delta g$）；M3 提前验证候选数量偏置、rollout buffer 候选一致性单测与零特权信息泄漏；
- **执行节奏**：先在 `Exp03D` 跑通**同候选联合贪心基线**并做多动作顺序诊断，确认任务确实具备多步决策增益后再规模化训练 PPO。

### 3. 尚待实验验证的关键假设（后续实验必须实测回答）
1. **Exp03D（当前下一步）**：在 `exp03c_shelf35 / exp03c_shelf30` 上开放连续平面底盘移动（复用 `TaskFrame` + `IdealSimBasePoseProvider` 理想相对变换），充分释放机械臂多角度自适应抓取能力后，实测底盘移动的净收益大小（特别是 `S3 / S6` 场景），以及在 S5/S6 场景下多步动作顺序（先看后移 vs 先移后看）相对同候选联合贪心是否存在足够大的真实改善空间；
2. **Exp04（M3）**：在 M2C/M2D 积累的正式真实物理数据集上，学习型抓取可执行性评价 MLP（$P_\phi(\text{Success}\mid s_t, g_i)$）相对纯几何规则评价是否带来显著准确率/校准度提升，从而决定论文最终走路线 B（双学习模块）还是路线 A（单学习模块保底）；
3. **后期可选消融与鲁棒性验证**：移后清空精细 3D 地图重观察消融、注入定位噪声的鲁棒性测试（不用于主训练），以及实车 D435 近距深度/内参手眼/Cartographer 漂移/NUC 耗时核查（视进度决定）。

---

## 三、仓库与实验文件管理规范

1. **核心复用库**（`mobile_manipulator/`）：按能力分模块（`kinematics/`、`perception/`、`tasks/`、`scene/`、`envs/`、`sim/`、`control/`），各阶段 RL 环境独立文件，不破坏已归档里程碑；
2. **实验入口**（`launch/experiments/<exp_id>/`）：按实验独立子目录；
3. **原始运行产物**（`generated/experiments/<exp_id>/<YYYYMMDD_HHMMSS>_<tag>/`，Git 忽略）：存 `.npz`/`.zip`/`summary.json`/`*.png`/日志；
4. **科研进度与结论文档**（`docs/research/`，Git 跟踪）：总账 `PLATFORM_PROGRESS.md` + 文献 `literature/` + 结论 `experiments/<exp_id>/<YYYYMMDD_HHMM>_<topic>.md`。

---

## 四、更新日志

- **2026-12-16（M2C 一体化同色货架、静止底盘多视角 FK 融合与 Ch.3 正式数据集启动完成）**：新建带瓶肩复合刚体水瓶 [shouldered_bottle.usda](../../description/objects/shouldered_bottle.usda) 与独立一体化浅灰同色货架 [unified_shelf_scene.py](../../mobile_manipulator/scene/unified_shelf_scene.py)（`exp03c_shelf35` / `exp03c_shelf30`，8 实例库，非激活物体全移至 `x=-2.50 m` 视锥外）；建立 `TaskFrame` + 首版 `IdealSimBasePoseProvider`（[task_frame.py](../../mobile_manipulator/perception/task_frame.py)）与静止底盘 FK 多视角融合模块（[multiview_fusion.py](../../mobile_manipulator/perception/multiview_fusion.py)，`50³` 互斥三态 3D 栅格 + 3D 自由空间雕刻 + `32×32` 2.5D BEV + 顶板预筛）；在 10 组 S1–S7 工况上完成离线分级、配对噪声消融（`N0_clean` 静止可行 `62.5% -> 100.0%`、`FP|Plan 28.6% -> 0.0%`；`N3_moderate` 2-View `66.7% -> 83.3%`、`FP|Plan 27.3% -> 4.8%`）与真实 PhysX 闭环（含 `S2a` 1V 失败 -> 3V `+33.7 mm` 成功、`S3b` 30 cm 压力层 `+31.3 mm` 成功、`S6` 未检出续观恢复、`S7` 0 碰撞拒止），启动首批第三章正式数据集（366 候选、14 执行：`8` 胜 / `6` 负、0 碰撞、100% 白名单与去世界绝对坐标验证），归档 [20261216_1610_exp03c_multiview_fusion_report.md](experiments/exp03c_occlusion_fusion_maps/20261216_1610_exp03c_multiview_fusion_report.md)。
- **2026-12-16（M2B-3 轻量语义分割接口与小规模真物理闭环完成，M2B 全部收口）**：新增统一可插拔分割模块 [segmenter.py](../../mobile_manipulator/perception/segmenter.py)（显式传入 `target_class`、`target_class_to_shape_family` 纯类别先验映射、支持 `Oracle / Degraded / Semantic / Instance` 扩展位），特征白名单新增纯在线字段 `seg_target_confidence`；独立采集 180 帧颜色/位置/视角/光照随机化合成帧并在现有 PyTorch 环境训练 `LiteSegUNet`（343.6K 参数，CPU `63–73 ms/帧`）；17 帧未参与训练缓存一次性评测 `mIoU=0.8922 / Top1GT=14/17 / 严格缺席拒识 19/20`；6 组真实 PhysX 闭环含偏色光照、桌面/货架局部遮挡抽出与缺席拒识，执行 `4/4` 通过、缺席 `1/1` 安全拒识、0 碰撞、80 条候选 `100%` 通过白名单与空标签审计，归档 [20261216_1510_exp03b3_segmenter_report.md](experiments/exp03b_observed_grasp_candidates/20261216_1510_exp03b3_segmenter_report.md)；修正 `run_exp03b3_physx.py` 中 `spec.expect_target_present` 不参与在线执行门控，明确已知自本体位姿/未知动态物体几何与理想定位主训练边界，统一文档型号为 **RealSense D435**。
- **2026-12-16（M2B-2 独立复核修正、架构同步与归档提交）**：修复夹爪 `180°` 翻转后非对称 D435 支架/掌部净空与三态可见性偏差（`GraspPlanner6D.plan` 支持 `allowed_flips` 锁定，离线重算 232 候选 0 负净空漏过，受影响 2 组货架水瓶针对性 PhysX 复核 `2/2 PASS`）；建立显式在线可观测特征白名单 `OBSERVABLE_CANDIDATE_FEATURE_WHITELIST` 严格隔离噪声与实验元数据；补齐任务等权配对表（`N3_moderate` `95.2% vs 71.4%`）并修正报告口径；在总账正式纳入 M2C/M2D 的 `task_frame` 与 `BasePoseProvider` 位姿管理架构及 M2B-3 轻量接口收敛原则。
- **2026-12-16（M2B-2 参数化深度与掩膜退化配对实验完成）**：实现严格配对独立子流退化模块 [sensor_degradation.py](../../mobile_manipulator/perception/sensor_degradation.py)，完成 Stage 1 476 组纯 CPU 离线退化矩阵（`N0/N1/N2/N3 × 轻中重 × 3 种子`）与 Stage 2 共 32 组真实 PhysX 验证（含分层非 Top-1 采样与离线 FP 边界校准），暴露 `N3_moderate` 优/劣视角 `96.7% vs 71.4%` 鸿沟、`N2_moderate` 货架低平视角真实 `PHYS_FAIL@L7`（`-0.2 mm`）及高重心水瓶 `PHYS_FAIL@L5`（碰飞 `152.8 mm`），归档 [20261216_1400_exp03b2_noise_report.md](experiments/exp03b_observed_grasp_candidates/20261216_1400_exp03b2_noise_report.md)。
- **2026-12-16（M2B-1 审计修正、针对性复核与 17 组观测缓存归档）**：完成 8 项独立复核修正——互斥占用优先三态可见性、在线/离线统一有限指长局部扫掠夹持宽度、拆分独立离线评测模块 [m2b_offline_eval.py](../../mobile_manipulator/perception/m2b_offline_eval.py) 并消除 `offline_task_gt_feasible` 硬编码、补充候选级 `L2/L3/L4` 分解与规划前后双套排名、扩展候选数据集字段（`tcp_offset_z_m / grasp_pose / flipped_180 / pre_plan_rank`）并保存 17 组单帧原始观测缓存；受影响 11 组针对性 PhysX 复核执行 `10/10` 通过、`occ_box_V_occ_front` 规划安全拒止（`0` 物理碰撞），同步增补 [20261215_2300_exp03b1_report.md](experiments/exp03b_observed_grasp_candidates/20261215_2300_exp03b1_report.md) 后提交 M2B-1。
- **2026-12-15（M2B-1 完成 17 组零真值配对多视角 RGB-D 全物理闭环）**：完成 3 项底座修正（逐碰撞对 `q_home` 豁免、预开口超时失败、未执行 `physical_collision=None`）与在线零真值泄漏隔离；新增纯 CPU 单帧几何拟合/三态可见性/连续自适应 6-DoF 候选模块 [observed_grasp_candidates.py](../../mobile_manipulator/perception/observed_grasp_candidates.py)；在开放桌面（13 组）与 35 cm 货架（4 组）配对多视角实验中取得 `17/17` 端到端物理通过（`0` 碰撞、272 条规范候选记录），并定量揭示低平/遮挡单视角下误差增至 `10.6–19.1 mm`、货架抽出余量缩至 `+1.1 mm` 的主动感知需求，归档 [20261215_2300_exp03b1_report.md](experiments/exp03b_observed_grasp_candidates/20261215_2300_exp03b1_report.md)。
- **2026-12-15（M2A.5 完成归档与严格包络复核 + 论文顶层主线收敛）**：完成纯 CPU 90 单元货架扫描与 `35 cm` 货架 14 组预设用例验证（历史运行预设用例结果一致 14/14：7 组执行、7 组规划拒绝；严格 3D 实际姿态包络最远点复核中，5 组移动用例 `S3b–S7b` 双向净空 `+14.2..+42.8 mm` 全部通过，2 组固定 `x=0.50` 45° 用例 `S1/S2` 精准暴露掌部推挤+外抬回摆导致悬停后缘越界 `-5.7/-3.5 mm`），归档 [20261215_2155_exp03a5_shelf_report.md](experiments/exp03a5_shelf_reachability/20261215_2155_exp03a5_shelf_report.md)；同步落定自适应预开口单一参数源、规划碰撞拦截/物理碰撞分离与未执行物理标签为空规范，以及 M2C+ 独立一体化同色货架模型要求。
- **2026-12-15（M2A 真实 11/17 归档 + 提前引入 M2A.5 货架诊断）**：完成 M2A 全 17 组真实物理验证并归档 [20261215_2047_exp03a_report.md](experiments/exp03a_multiangle_physics_grasp/20261215_2047_exp03a_report.md)（Part A 8/9、Part B 固定 0/3 vs 移动 3/3、Part C 0/2 诚实保留失败样例、通过规划后执行 11/11）；采纳 Codex 交叉复核建议，正式将**受限货架（场景 B）提前为核心主战场**、开放桌面（场景 A）作为基础对照，并新增 **M2A.5** 开展纯 CPU 货架可达性与微抬抽出轨迹诊断及代表性 PhysX 验证。
- **2026-12-15（M1 勘误 + M1.5 完成）**：结合 Codex 对抗审查在本地真实 URDF 复现并修复 `rm4d.py` 两个 Bug（全零地图 `valid=False`、非法零向量/NaN 校验），新增 `comfort_binary` 公平消融模式与总内存统计；完成 M1.5 全套 6 项离线专项诊断（报告 [20261215_1341_m1_5_diagnostics_report.md](experiments/exp02_rm4d_comfort_map/20261215_1341_m1_5_diagnostics_report.md)），对 M1 报告追加正式勘误，并将 M2 细化为 `Exp03A–03D`、M3 升级为动态候选 Masked PPO。
- **2026-12-13（M1 初版完成）**：完成 M0 提交（`c88786b`）、旧文档归档与 `AGENTS.md` 瘦身；完成 M1 `ComfortRM4D` 初版建表与提交（`7a5eaa7`）；归档顶会文献综述 [20261213_gemini_deep_research_survey.md](literature/20261213_gemini_deep_research_survey.md)。
- **2026-12-12（M0 完成）**：完成阶段一固定底盘 4096 步 PPO 与 12 局真物理验收。
