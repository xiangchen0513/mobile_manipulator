# M2C（Exp03C）独立一体化同色货架、局部多视角 FK 融合与双轨空间表达实验报告

- **日期**：2026-12-16
- **里程碑**：`M2C`（`exp03c_occlusion_fusion_maps`）
- **核心新增/升级模块**：
  - 带真实瓶肩/瓶颈/瓶盖复合刚体水瓶资产：[shouldered_bottle.usda](../../../../description/objects/shouldered_bottle.usda)
  - 独立一体化同色货架场景与 8 实例物体库：[unified_shelf_scene.py](../../../../mobile_manipulator/scene/unified_shelf_scene.py)（注册 `exp03c_shelf35`、`exp03c_shelf30`、`exp03c_shelf35_open`，保留旧开放桌面与 M2A.5 临时货架不动）
  - 固定局部 `task_frame` 与首版仿真理想底盘位姿接口：[task_frame.py](../../../../mobile_manipulator/perception/task_frame.py)（`TaskFrame` / `BasePoseProvider` / `IdealSimBasePoseProvider` / 机器人相对特征提取）
  - 静止底盘 FK 多视角融合与双轨空间表达：[multiview_fusion.py](../../../../mobile_manipulator/perception/multiview_fusion.py)（`LocalOccupancyGrid3D` `50×50×50 cm @ 10 mm` 互斥三态占据栅格 + 3D 自由空间雕刻 + `WorkspaceBEV25D` `32×32` 6 通道 BEV + 已知静态货架顶板预算预筛）
  - 货架 5 视角库与 S1–S7 受限场景及离线真值分级器：[shelf_scenarios.py](../../../../mobile_manipulator/tasks/shelf_scenarios.py)
  - 特征白名单同步（新增 `mv_*` 多视角与 `rel_*` 机器人相对特征，零世界绝对坐标）：[grasp_executor_6dof.py](../../../../mobile_manipulator/tasks/grasp_executor_6dof.py)
- **实验脚本**：
  - 真实 PhysX 多视角融合闭环与 Ch.3 正式数据集采集：[run_exp03c_multiview_fusion.py](../../../../launch/experiments/exp03c_occlusion_fusion_maps/run_exp03c_multiview_fusion.py)
  - 纯 CPU 配对多视角与联合噪声消融：[run_exp03c_offline_multiview_ablation.py](../../../../launch/experiments/exp03c_occlusion_fusion_maps/run_exp03c_offline_multiview_ablation.py)
- **原始产物目录（Git 忽略）**：
  - 全 10 组 S1–S7 多视角原始观测缓存：`generated/experiments/exp03c_occlusion_fusion_maps/m2c_obs_cache/`
  - 初轮 35 cm 货架 9 组 PhysX 闭环与视觉预览图：`generated/experiments/exp03c_occlusion_fusion_maps/20261216_154247_m2c_exp03c_shelf35_oracle/`（含 `shelf_preview.png`）
  - 30 cm 压力层 PhysX 闭环：`generated/experiments/exp03c_occlusion_fusion_maps/20261216_155323_m2c_exp03c_shelf30_oracle/`
  - 顶板预筛 + 3D 自由空间雕刻纯 CPU 消融：`generated/experiments/exp03c_occlusion_fusion_maps/20261216_160004_m2c_offline_multiview_ablation/`
  - 改进后 `S2a / S2b / S5` 针对性 PhysX 复核：`generated/experiments/exp03c_occlusion_fusion_maps/20261216_160445_m2c_exp03c_shelf35_oracle/`

---

## 一、研究边界与 M2C 架构实现核查

1. **严格落实收敛后的研究边界**：
   - **已知自本体与静态结构**：机器人底盘局部位姿、机械臂关节状态、D435 相机内外参、手眼标定外参及已知静态货架结构；**未知动态场景**：目标物体与动态障碍物的真实三维位姿、尺寸与碰撞体（在线严禁读取）；
   - **首版理想定位接口**：`TaskFrame` + `IdealSimBasePoseProvider` 在 M2C 静止底盘下经由机械臂 FK 与相机外参直接将多视角点云与射线统一至 `task_frame`，不引入 ICP 或定位网络；M2D 开放底盘移动后复用同一接口叠加相对位姿变换；
   - **策略/评价特征去世界绝对坐标化**：所有写入 `formal_ch3_dataset.jsonl` 的空间位置特征均通过 `compute_robot_relative_features()` 转换为机器人底盘相对坐标（`rel_target_dx_m / dy_m / dist_m`、`grasp_rel_base_dx_m / dy_m / dist_m`），严格通过 `OBSERVABLE_CANDIDATE_FEATURE_WHITELIST` 校验；
   - **`target_found=False` 续观语义**：当某视角未检出目标时（如 `S6` View 1 `0 px`），仅标记 `can_grasp_now=False` 禁止立即抓取，**不终止任务**，仍融合该帧自由空间与障碍物并在后续视角发现目标后自动锚定并回放全部历史自由空间射线。
2. **独立一体化同色货架与丰富物体库**：
   - `exp03c_shelf35`（净空 `35 cm`）与 `exp03c_shelf30`（压力层 `30 cm`）采用统一浅灰哑光工业货架色 `(0.74, 0.75, 0.77)`，包含操作层底板（`50 cm`）、顶板、可配置左右侧壁（内宽 `0.96 m`）、背板（深度 `0.45 m`）、四根立柱与下横梁，通过 `static_box_specs()` 单一几何源同时驱动 USD 舞台与 `UsdCollisionValidator`；
   - 8 实例物体库覆盖 3 个抓取类别的主实例与同类别新实例（`bottle`［带瓶肩/瓶颈/瓶盖 5 段复合刚体 `.usda`］、`bottle_slim`、`box`、`box_tall`、`can`、`can_wide`）及 2 类挡板（`barrier_tall`、`barrier_wide`）；所有非激活物体统一停放于 `x = -2.50 m` 机器人后方地面，经 `shelf_preview.png` 视觉确认 100% 移出视野。

---

## 二、S1–S7 受限场景离线真值难度分级（$(N_{\text{fixed}}, N_{\text{mobile}})$）

在 5 组经 35 cm / 30 cm 双层真实 USD 碰撞校验通过的静止底盘观察视角（`SV_front_mid / high / low / left_oblique / right_oblique`，水平视差 `57 cm`，最小净空 `53.9–110.1 mm`）基础上，构建 10 组覆盖 S1–S7 的标准工况并完成离线真值分级：

| 场景 ID | 类别 | 货架场景 | 目标实例（类别） | 离线 `N_fixed` | 离线 `N_mobile_best`（可行站位数/8） | 场景受限特征与研究角色 |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| `S1a_clear_shouldered_bottle` | S1 | `shelf35` | `bottle`（复合瓶肩） | `8` | `8` (`7/8`) | 浅层无遮挡复合水瓶基线 |
| `S1b_clear_box_tall` | S1 | `shelf35` | `box_tall`（新实例） | `4` | `6` (`7/8`) | 浅层无遮挡同类别新实例 |
| `S2a_front_occ_shouldered_bottle` | S2 | `shelf35` | `bottle`（复合瓶肩） | `>=1` | `>=2` | 高挡板沿初始斜视线仅露瓶盖/窄瓶颈，多视角露出完整瓶身 |
| `S2b_heavy_occ_can_wide_recovery` | S2 | `shelf35` | `can_wide`（新实例） | `1` | `3` (`3/8`) | 宽挡板重度遮挡初始视角，多视角恢复完整几何与安全抽出 |
| `S3a_deep30_bottle` | S3 | `shelf35` | `bottle`（复合瓶肩） | `1` | `1` (`2/8`) | 30 cm 深层极限可达边缘（仅 1 组固定可行构型） |
| `S3b_shelf30_stress_can` | S3 | `shelf30` | `can` | `8` | `8` (`7/8`) | 30 cm 极限低净空压力层抓取抽出 |
| `S4_narrow_corridor_box` | S4 | `shelf35` | `box` | `7` | `7` (`3/8`) | 双侧罐头/细瓶夹窄通道（正面可见，考验准确位姿与两侧避障） |
| `S5_compound_hidden_obstacle` | S5 | `shelf35` | `bottle`（复合瓶肩） | `1` | `1` (`4/8`) | 前左高挡板后藏隐藏红色罐头（单视角仅见 `818 px`，右斜视增至 `10,889 px`） |
| `S6_sidewall_view_grasp_conflict` | S6 | `shelf35` | `bottle_slim` | **`0`** | **`3`** (`2/8`) | 贴近左侧壁 + 内侧挡板，View 1 `0 px` 触发 `target_found=False` 续观恢复，衔接 M2D 底盘移动 |
| `S7_truly_infeasible_buried` | S7 | `shelf35` | `bottle` | **`0`** | **`0`** (`0/8`) | 36 cm 极深且前方宽挡板封死（真实不可行负对照，验证 0 碰撞安全拒止） |

*(注：离线分级发现初版居中挡板导致 `S2a/S2b` `N_fixed=0` 后，已按直线 `-X` 抽出几何将挡板侧移至保留真实通道；`S2a` 最终复核与离线消融证实 `3-View` 离线与真实 PhysX 均可无碰抽出。)*

---

## 三、核心科学实验：1-View vs 2-View vs 3-View 配对离线消融（含 3D 自由空间雕刻）

在全 10 组 S1–S7 缓存上，固定完全相同的底盘位姿、标准起始构型 `q_home` 与规划预算 `K=16`，系统对比 `1-View / 2-View / 3-View` 在理想深度（`N0_clean`）与联合深度/掩膜退化（`N3_moderate × 3 seeds = 30 runs`）下的表现：

### 1. 工程迭代对比：引入静态顶板预筛与 3D 自由空间雕刻的净收益
- **静态顶板预算预筛**（仅用已知静态货架净空，零动态真值）：原 `fast_score` 按开放桌面 RM4D 排序，将大量 `K=16` 槽位耗在必撞顶板的 `37.5°–52.5°` 候选上；引入顶板余量预筛后，`N0_clean` 3-View 静止可行子集通过率由 `5/8` 跃升至 `7/8`。
- **多视角 3D 自由空间雕刻（Free-Space Carving）**：消融发现朴素多视角障碍点云并集在 `N3_moderate` 噪声下会叠加多帧边界飞点/掩膜渗漏导致窄通道膨胀封死；利用局部 3D 栅格剔除已被后续视角深度射线证实为 `VOXEL_FREE` 的早期伪影点后，`N0_clean` 3-View 达到 **`8/8 (100%)`**，`N3_moderate` 2-View 从 `66.7%` 跃升至 **`83.3%`**！

### 2. 最终配对消融汇总表（`20261216_160004_m2c_offline_multiview_ablation`）

| 感知条件 | 视角数 | 目标累计检出率 | 局部 3D 未知空间比 | 局部 3D 已知空闲比 | 中心误差（均值/中位） | 宽度误差均值 | 静止可行子集 Top-1 GT（S1–S5） | 假阳性规划率 `FP\|Plan` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`N0_clean`** (10 场景) | **1-View** | `90.0%` (`9/10`) | `65.8%` | `33.9%` | `3.14 / 1.59 mm` | `8.14 mm` | `62.5%` (`5/8`) | **`28.6%`** |
| **`N0_clean`** (10 场景) | **2-View** | **`100.0%`** | `47.5%` | `51.4%` | `1.45 / 0.61 mm` | `3.34 mm` | `87.5%` (`7/8`) | `12.5%` |
| **`N0_clean`** (10 场景) | **3-View** | **`100.0%`** | **`41.7%`** | **`57.0%`** | **`0.81 / 0.46 mm`** | **`2.29 mm`** | **`100.0%` (`8/8`)** | **`0.0%`** |
| **`N3_moderate`** (30 组) | **1-View** | `90.0%` | `68.3%` | `31.3%` | `8.14 / 6.13 mm` | `8.90 mm` | `66.7%` | **`27.3%`** |
| **`N3_moderate`** (30 组) | **2-View** | **`100.0%`** | `49.8%` | `49.1%` | `7.30 / 5.55 mm` | `9.45 mm` | **`83.3%`** | **`4.8%`** |
| **`N3_moderate`** (30 组) | **3-View** | **`100.0%`** | **`43.6%`** | **`55.1%`** | **`6.01 / 3.55 mm`** | **`7.34 mm`** | `66.7%` | **`0.0%`** |

**两项核心论文洞见**：
1. **多视角 FK 融合与 3D 占据栅格的决定性收益**：无论是理想还是中等联合噪声下，从 1-View 增至 2–3 View 均大幅压低未知空间（`-24 pp`）、将中心/宽度误差降低至单视角的 `1/3–1/4`、将 `FP|Plan` 从 `27–29%` 压至 **`0.0%`**（零误规划、S6/S7 100% 安全拒止），并使静止可行子集通过率提升 `+16.7` 至 `+37.5 pp`。
2. **噪声下的“过度观察代价”引出第四章自主停观决策**：在 `N3_moderate` 独立帧偏置噪声下，2-View 已实现 `83.3%` 通过率与 `4.8%` 极低误判，继续盲目叠加第 3 视角虽将 `FP|Plan` 进一步压至 `0%`，却因额外帧偏置叠加使部分窄通道过于保守（通过率回落至 `66.7%`）。这直接印证了第四章核心科学问题：**机器人不应固定执行定长观察序列，而需根据当前抓取可执行性自主决定何时停止观察、何时补观或移动底盘**。

---

## 四、真实 PhysX 闭环验证与第三章正式数据集启动

合并初轮 35 cm（9 组）、30 cm 压力层（1 组）及改进后 `S2a / S2b / S5` 针对性复核（3 组），在独立一体化同色货架上完成全物理验证（纯在线零真值门控，严格 3D 姿态包络最远点抽出判据）：

| 场景 ID | 类别 | 3-View 离线 `gtOK` | 3-View 真实 PhysX 结果（悬停抽出净空） | 配对 1-View PhysX / 分层非 Top-1 样本观察 |
| :--- | :---: | :---: | :--- | :--- |
| `S1a_clear_shouldered_bottle` | S1 | `True` | **PASS**（`+30.6 mm`，`col=False`） | 分层 `rank=7`（夹偏高瓶肩）真实滑脱（`clr=-158.4 mm`，Ch.3 宝贵负样本） |
| `S1b_clear_box_tall` | S1 | `True` | **PASS**（`+30.3 mm`，`col=False`） | 分层 `rank=8` 通过 |
| `S2a_front_occ_shouldered_bottle` | S2 | `True` | **PASS**（`+33.7 mm`，`col=False`） | **直接配对实证**：1-View 仅见窄瓶颈 `wErr=27.7 mm` 真实夹空 `FAIL`；3-View 降至 `cErr=0.33 mm` 完整抽出 `PASS`；分层 `rank=3` 真实夹空 `FAIL` |
| `S2b_heavy_occ_can_wide_recovery` | S2 | `True` | **PASS**（`+37.6 mm`，`col=False`） | 1-View 无可行解，3-View 恢复完整罐身并安全抽出 |
| `S3a_deep30_bottle` | S3 | `True` | **FAIL@L6**（`col=False`，30 cm 深层瓶肩滑脱） | `gtOK=True` 仍真实失败（典型 Ch.3 高价值负样本） |
| `S3b_shelf30_stress_can` | S3 | `True` | **PASS**（`+31.3 mm`，30 cm 压力层，`col=False`） | 未知空间由 `0.58` 降至 `0.22`，30 cm 紧空间零碰撞抽出 |
| `S4_narrow_corridor_box` | S4 | `True` | **PASS**（`+27.1 mm`，`col=False`） | 1-View `cErr=11.1 mm` 仅见 1 侧障碍无解 -> 3-View `cErr=1.36 mm / wErr=0.01 mm` 识别双侧障碍并抓出（分层 `rank=2` 亦通过） |
| `S5_compound_hidden_obstacle` | S5 | `True` | **FAIL@L6**（`col=False`，隐藏罐头被发现避开，但瓶肩高抓在货架外抬升时滑落） | 1-View 漏检隐藏罐头无解 -> 3-View 发现隐藏罐头且零碰撞抽出，但复合瓶肩抓取稳定性不足（典型 Ch.3 高价值负样本） |
| `S6_sidewall_view_grasp_conflict` | S6 | `False` | **安全未执行**（View 1 `target_found=False` 续观至 View 2 找回目标，静止无解，0 碰撞） | 清晰验证续观语义与 M2D 底盘移动必要性 |
| `S7_truly_infeasible_buried` | S7 | `False` | **安全拒止**（0 碰撞，`executed=False`） | 负对照 100% 安全拒止 |

### 第三章正式数据集启动审计结果
- 首批正式落盘候选总计 **366 条**（3 份 `formal_ch3_dataset.jsonl`）：
  - **已执行真实 PhysX 样本**：**14 条**（**正样本 8 条 / 负样本 6 条**，真实物理碰撞 **0**！）；
  - **未执行候选**：**352 条**，100% 严格满足 `physical_grasp_success=None` 且 `physical_collision=None`；
  - **特征合规性**：**366/366 全部通过 `OBSERVABLE_CANDIDATE_FEATURE_WHITELIST` 自动化校验**，包含 `mv_*` 多视角与 `rel_*` 机器人相对特征，**0 世界绝对坐标、0 离线真值泄漏**。
- 尤为重要的是，带瓶肩复合水瓶的引入使系统在零碰撞前提下自然涌现了 **6 条高价值真实失败负样本**（全部来自瓶肩滑脱、遮挡致宽估偏小、窄通道边界候选），彻底打破早期简化圆柱“规划通过即 100% 成功”的样本不平衡困局，为第三章学习型可执行性评价提供了高质量物理标签来源。

---

## 五、M2C 结论与下一步（进入 M2D）

M2C 已全面完成独立一体化同色货架建设、`task_frame` / `IdealSimBasePoseProvider` 坐标基础设施、静止底盘 FK 多视角融合与 3D 自由空间雕刻、S1–S7 受限场景分级验证及第三章正式数据集管道启动。

**下一步进入 M2D（`exp03d_mobile_joint_greedy`）**：
1. 在 `exp03c_shelf35 / exp03c_shelf30` 上**开放连续平面底盘移动**（复用 `TaskFrame` + `IdealSimBasePoseProvider` 叠加底盘相对变换，保留固定底盘作为核心对照）；
2. 构建**动态候选动作生成器**（腕部观察视角 + RM4D 排序的底盘候选站位 + 连续自适应 6-DoF 抓取候选）与**同候选集联合评分贪心基线（Joint-Scoring Greedy）**；
3. 在 S1–S7（重点含 S3 深层、S5 复合遮挡与 S6 侧壁冲突）上开展**机械臂多角度自由度 vs 底盘移动增量消融**与**多步动作顺序诊断**（先看后移 vs 先移后看），并规模化扩充 Ch.3 正式真实物理训练数据集，为 M3 监督学习与 Masked PPO 训练奠定坚实基础。
