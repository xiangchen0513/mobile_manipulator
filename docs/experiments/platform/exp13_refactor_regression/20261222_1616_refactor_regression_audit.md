# 重构回归、观测与抓姿一致性及执行偏差复核

2026-12-22 · platform · exp13_refactor_regression · Q3 · Q4 · Q5 · Q12 · 待复核

## 结论与边界

本轮围绕方案 C 改进版重构后的公共入口、多环境真实网络、多站位观测与候选库、离线 USD 与有限 Isaac Sim 冒烟、第七批控制反例与持物模型及暖启动分支覆盖，完成 `13A–13F` 六组闭环核查。**核心结论：**

1. **输入错配修复且未波及历史实验（13A）**：独立复现并彻底修复 Codex 报告的 4 类公共入口输入错配及 `bool("false")` 等配置隐患；对 `exp06–exp11` 只读追溯确认 `0/6` 批次、`0/81` 脚本受错配影响，无需对旧批次发布数值勘误。
2. **多环境真实网络与双规划器等价性补齐（13B）**：在 `env_edgegrasp`、`env_graspgenx`、`env_curobo` 串行完成 `EdgeGraspNet-std`（50/50 候选）、`GraspGen-X Diffusion`（64/64 候选）真实 GPU 前向全字段配对，以及 `self_grasp_planner_6d` 与 `curobo_grasp_planner` 同题通过/拒止分段审计，全部 0 回归。
3. **多站位融合与候选库已防串扰，但上游局部 ID 须显式全局化（13C）**：`C06/C10` 4 站位实测点云与任务系往返误差达机器精度（`<5e-16 m`），`GraspCandidateStore` 已补齐跨场景/跨方法同名局部 ID 拦截、近邻站位舍入碰撞拦截、5 元组多分支/翻转共存与 PhysX 标签防覆盖保护。
4. **离线 USD 11/11 全过，单实例无头 Isaac 冒烟打通双主场景与公共执行器（13D）**：`ParallelConfigurationTests`、`ParallelUsdTests`、`WheelVisualTests` 在离线 USD 环境 11/11 PASS；单 headless 实例（`--device cpu`，无前馈冻结控制）完成开放桌面→同实例切场→受限货架 `C02` 实时双视采集、在线规划审计与公共 `execute_grasp_6dof` 完整 L1–L7 物理执行（单幕仅验证通路可用，不构成统计成功率）。
5. **控制反例定位首处偏离，微抬末单次更新可消除 >99% F1 抽出偏差（13E）**：定位 `FF_C02_2v` 首处显著分叉在 `transit` 第 86 步 `q3`；对比旧 16 帧保护与 4 个离线候选指标并显式披露后验阈值；F1 抽出段离线诊断表明，微抬末按当时实测相对位姿单次更新（离线诊断上限）可将第 34 名最大角点误差由 `86.43 / 82.91 mm` 压至 `0.45 / 0.32 mm`。
6. **保留已知构型+补充求解显著提升低初值覆盖，仓库外 CWD 入口全部正常（13F）**：验证环境/开口变化可立即淘汰失效旧解，且 `mobile_manipulator.modules` 与 `real_offline_intake` 在 `/tmp` 仓库外目录运行与仓内逐值一致。

### 首屏总览（测试对象、实际覆盖路径、基准、结果与仍未验证项）

| 测试对象 | 实际覆盖路径 | 对照基准 | 结果 | 仍未验证项 |
|---|---|---|---|---|
| 13A 输入契约与历史影响 | `pipeline.py`、`cached.py`、`online_replay.py`（字典/YAML/CLI、`grasp_generation` & `full_plan`） | Codex 4 反例 `probe.py` + `exp06–exp11` 原始存档与 `exp11` R2 快照 | **PASS**（4 反例全拦截，15/15 集成单测过；`0/6` 批次、`0/81` 脚本错配） | 未覆盖外部调用方绕过 `pipeline.py` 直接手写 JSON 的自定义脚本 |
| 13B 端到端传递、隔离与真实 GPU 网络 | CPU 透传/同进程隔离/真值钩子；`env_edgegrasp` / `env_graspgenx` / `env_curobo` 串行前向与双规划器同题审计 | `exp11` 重构前基准 + `76b410c` 同口径 + 独立 15 轴 OBB 审计 | **PASS**（EdgeGrasp 50/50 差 `0.0 mm`；GraspGen-X 64/64 差 `1.3e-4 mm`；双规划器 C02/C08 通过、C10 拒止，边界跳变 `0.0 rad`） | `curobo_grasp_planner` 未对所有 10 场景全量重跑物理；历史 `fixed_plan` 仅含端点故不宣称逐点等价 |
| 13C 多站位观测与候选库 | `multibase_replay_v1` C06/C10 4 站位 + 合成非零平移/yaw 对照 + `GraspCandidateStore` 压测与存盘往返 | 合成真变换 + `exp06` 11,545 候选旧库向后兼容加载 | **PASS**（5/5 单测过；旧库零错加载；验证未知率下降≠抓姿自动改善，单站位失败不删本体） | 4 站位候选评估仅做离线规划/OBB，未做多站位真实 PhysX 执行（`physx_outcome=null`） |
| 13D 离线 USD 与有限 Isaac 冒烟 | 离线 `pxr` 11 项单测 + 静态审计；单 headless `--device cpu` 开放桌面→同实例切场→货架 `C02` 公共 `execute_grasp_6dof` | 冻结资产 `parallel_gripper.usda` / `v02` + 冻结默认位置控制（无前馈） | **PASS**（USD 11/11 PASS；同实例切场无残留；`C02` 公共执行 L1–L7 PASS，净空 `+40.4/+41.0 mm`，0 异常接触） | 仅测开放桌面+货架各 1 幕及 1 次正例抓取；未做多物品/遮挡/邻物/cuRobo 轨迹物理批次，不作统计推广 |
| 13E 控制反例与 F1 持物离线复核 | 只读复核 `exp10_batch7` `A_C02_2v`/`FF_C02_2v` 120 Hz 跟踪与 F1 #34/#48 `extract` 段 3 模型对比 | `exp10` `held7.py`（复算残差 `0.0 mm`）+ 原 16 帧振荡保护 | **完成诊断**（定位第 86 步首偏离；后验候选检出撤销振荡/提前 20 步预警展开滞后；微抬末更新误差降 >99%） | 尚未分离 TGS/迭代/摩擦各自因果；微抬末物体位姿属离线诊断上限，无在线估计实现 |
| 13F 暖启动分支覆盖与仓外 CWD CLI | `exp10` 128-FK 与 B6 双端记录 + `UsdCollisionValidator.check_path`；`/tmp` 启动两 CLI 入口 | 完全重优化 `fresh_reopt`；仓内根目录同配置运行输出 | **PASS**（`n=1` 端点 `46→102`、B6 连通翻转 `12→15`；障碍/开口变化立即拦截失效旧解；仓外 8/8 CLI 检查全过） | 缺少 B6 多分支完整 6-DoF 抽出轨迹记录，仅实测 `q_P→q_G` 直线连通性 |

### 历史既有问题、本轮已修复回归与后续能力建议区分

- **本轮已修复的重构入口缺陷（新回归/接口缺口）**：(1) `pipeline.py` / `cached.py` / `online_replay.py` 存在 4 类跨场景/跨视角/少帧补齐/固定用例覆盖静默错配与 `bool("false")` 漏洞 → 已全部修复并加 15 项自动化断言；(2) `GraspCandidateStore` 原先缺少跨场景局部 ID 冲突拦截、近邻站位键舍入碰撞检测、多 IK 分支/翻转共存键及 PhysX 标签防非 PhysX 覆盖保护 → 已补齐且 100% 向后兼容 `exp06` 旧库。
- **历史既有问题（非本轮重构引入，保持原状不弱化断言）**：(1) `exp10` `FF_C02_2v` 重力前馈展开滞后与撤销慢振荡盲区（原 16 帧保护漏报）；(2) F1 浅夹持在微抬段发生约 22° 绕杆转动致闭合末刚性假设低估向下净空 `24–28 mm`；(3) `tests/foundation/` 下 3 项早于 `76b410c` 的历史契约漂移（`test_contact_policy`、`test_configuration`、`test_dynamic_occluder` 的 `.occluder` / `extra_data_types` 差异，已于 `exp11` 对 `76b410c` 同口径核验，0 项新回归）。
- **后续能力建议（不属本轮回归）**：(1) 在上游或入库适配层统一采用 `make_global_candidate_id(case_id, n_views, method, local_id)`；(2) 为货架非中心/细长物体研究微抬后视觉/触觉单次位姿重估，并按 6 方向复验抽出走廊；(3) 独立诊断控制速度读回与撤销瞬态保护时，必须在未见测试轨迹上重新盲验阈值。

---

## 问题、对照与判据

本轮严格遵循 [任务书](../../../handoffs/2026-12/20261222_1458_gemini_post_refactor_validation.md) 与 [协作约束](../../../../AGENTS.md)：

- **受保护对象零改动**：不修改 `CarNav`、`third_party/`、`../curobo_mapping_demo`、原始观测回放、`exp06–exp12` 封存目录与历史校验清单、机器人 USD/URDF、冻结控制参数及根目录长期研究文档。
- **变更前快照可独立复核**：修改 `pipeline.py` 前，已将 `exp11` 第二轮受哈希保护源码按原相对路径保存至 `generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify_src_snapshot/`，并验证 `43/43 OK`。
- **在线与离线严格隔离**：在线规划与选择阶段禁止读取 `offline_gt*`（通过临时去真值副本 + `sys.addaudithook` 实测拦截验证）；离线真值、虚拟平面与微抬末实测位姿仅作事后诊断，不计入在线能力或物理成功率。
- **禁止静默覆盖**：所有新产物写入全新目录 `generated/experiments/exp13_refactor_regression/20261222_1510_exp13_validation/`，且重跑 `verify_modular_equivalence.py` 与各验证脚本均显式指定新输出目录。

---

## 配置、版本、数据划分与预算

- **代码基线**：分支 `research/active-view-ppo`，重构前备份提交 `HEAD = 76b410c`（保留工作区未提交的 `exp11/exp12/real_io/exp13` 成果，未执行任何 Git 写操作）。
- **主机与多环境**：个人笔记本 `NVIDIA GeForce RTX 2060 (6144 MiB)`，串行切换运行环境：
  - 基础 Python 3.10（CPU 单线程 `OPENBLAS_NUM_THREADS=1`）：`13A`、`13B-CPU`、`13C`、`13E`、`13F` 及核心单测；
  - `env_edgegrasp`（PyTorch `2.6.0+cu124`，`seed=42`）：`EdgeGraspNet-std` 全字段配对（`C08` 2 视，50 候选）；
  - `env_graspgenx`（PyTorch `2.6.0+cu124`，`seed=42`，`gen/epoch_736.pth` + `dis/epoch_1056.pth`）：`GraspGen-X Diffusion` 全字段配对（`C02` 2 视，64 候选）；
  - `env_curobo`（项目内 `third_party/curobo` + CUDA）：`LiteSegUNet` / `VGN` / `BatchIK` / `CuRoboGraspPlanner` 配对及双规划器 3 例同题对比；
  - `env_isaaclab` 离线 USD（`omni.usd.libs-1.0.1` `PYTHONPATH`/`LD_LIBRARY_PATH`，不启 App）：11 项 USD 单测与静态审计；
  - `env_isaaclab` 单实例无头 Isaac Sim（`--headless --enable_cameras --device cpu --render-gpu 0 --rendering_mode performance`）：开放桌面与受限货架各 1 幕，1 次预选正例抓取。

---

## 样本、分母、结果与异常

### 一条完整成功链与一条完整拒止链（逐阶段证据）

| 阶段 | 完整成功链：`C02_shelf_simple_box` (`off_0130`) | 完整拒止链：`C10_shelf_pudding_corridor_neighbor` (`off_0044`) |
|---|---|---|
| 1. 在线观测与融合 | 双视 `SV_front_mid` + `SV_left_oblique`，`valid_depth_ratio=1.0`，零动态真值；`sys.addaudithook` 确认 `0` 次 `offline_gt` 读取 | 双视 `SV_front_mid` + `SV_left_oblique`，在线聚类检出右侧通道邻物 `/Observed/Obstacle_cluster_0`，`0` 次 `offline_gt` 读取 |
| 2. 候选生成与适配 | `offcenter_analytical` 生成 `38` 条（`38/38` 适配成功），透传复核抓姿中心/双轴/夹宽/TCP/开口差均 `0.0 mm` / `0.0 rad` | `offcenter_analytical` 生成 `18` 条（`18/18` 适配成功），`off_0044` 中心 `(1.0369, -0.0010, 0.5617)`，预开口 `78.4 mm` |
| 3. L1–L3（几何/IK/预抓） | `self_grasp_planner_6d` 与 `curobo_grasp_planner` 均 L1/L2/L3 PASS（`pregrasp` 净空 `29.426 mm`） | L1 适用、L2 IK 可达（`margin=26.25°`）、L3 预抓无碰；双规划器均进入 L4 直线进近校验 |
| 4. L4（进近/闭合/持物抽出） | 独立 15 轴 OBB 4 阶段全过（`self` `approach/closing/extract = 24.393 / 49.942 / 24.393 mm`，FK 残差 `1.44 mm / 0.358°`；`cuRobo` `extract = 23.864 mm`，FK `0.0001 mm / 0.0°`，段界跳变 `0.0 rad`，除 `unfold_from_home` 外越限 `0.0 rad`） | **双规划器均在 `L4_approach` 显式拒止**：`self_grasp_planner_6d` 独立 OBB 报 `-20.069 mm`（`xarm_left_finger/parallel_shape` vs `/Observed/Obstacle_cluster_0`）；`curobo_grasp_planner` 报 `curobo_approach_plan_failed` |
| 5. L5–L7（真实物理执行） | `13D` 货架实时双视 + 公共 `execute_grasp_6dof`（无前馈冻结控制）：闭合/微抬/抽出/悬停 2 s **全过 PASS**（实际 TCP 跟踪差 `7.72 mm`，抬升保持 `12.46 cm`，抽出末/悬停末净空 `+40.4 / +41.0 mm`，邻物漂移 `0.0 mm`，底盘驻车峰值 `1.267 mm`，`contact_safety=NORMAL`，0 异常接触） | **执行前审计拦截，未进入物理执行**（`valid=False`，`independent_audit_valid=False`），严格守住先审后执门禁 |

### 13A　输入与结果错配修复及历史影响追溯

- **4 类反例与配置边界修复**：在 `online_replay.py`、`cached.py`、`pipeline.py` 增加严格参数校验（`_strict_bool` / `_strict_int` / `_strict_allowed_flips`，拒绝 `"false"` 字符串被 `bool()` 误判、负索引/布尔索引）、固定用例 `plan_case_fixture` 与现场生成键强制互斥、视角数不足默认报错（须显式 `allow_fewer_views: true` 并分别输出 `requested_n_views` / `available_n_views` / `actual_n_views`）、重复缓存记录与 `case_id` / `n_views` / `base_pose_w` / `method` / `frame_id` / `units` 核对（历史 `exp06` 缓存缺失 `view_names` 时在 `unverifiable_fields` 显式标出 `view_names_order_absent_in_legacy_cache`），并拆分报告 `provenance` 中观测、生成、选择与规划来源。
- **复核结果**：重跑 Codex 原 `probe.py` 确认全部 4 个错配反例均抛出 `ModuleConfigError`，3 个合法正例结果不变；新增 `test_exp13_input_consistency_and_regression.py` 与原 `test_modular_registry_and_switching.py` 共 **15/15 PASS**。
- **历史影响只读追溯（`13a_history_audit.json`）**：
  - 按批次（分母 = `6`，`exp06–exp11`）：未走该入口 `2`（`exp09_batch6`、`exp10_batch7`）；证据足够且一致 `4`（`exp06_batch3`、`exp07_batch4`、`exp08_batch5`、`exp11_module_check`）；确认错配 `0`；记录不足 `0`。
  - 按脚本（分母 = `81`）：未走该入口 `68`；证据足够且一致 `13`；确认错配 `0`；记录不足 `0`。
  - 核对 `exp06_batch3/*raw_proposals*.json` 全部 `60` 条缓存记录与 `obs_replay_v1` `base_pose_w` 最大差 `0.0 m`。`exp06–exp10` 均未调用 `pipeline.py` / `cached.py`，`exp11` 仅使用一致输入，故**历史结果零受影响**。

### 13B　模块组合、同进程隔离与真实 GPU 网络/双规划器复验

- **CPU 透传、状态隔离与在线真值隔离（`13b_cpu_combos_and_isolation.json`）**：
  - 透传核对：`C02` 现场解析（`38` 生成 / `8` 可行，首解 `off_0130`）、`C08` 只读缓存 `edgegrasp_std`（`150` 生成 / `1` 可行，`edgegrasp_std_0002`）、`C08` 现场解析（`2` 生成 / `0` 可行，`L2_ik`）、`C10` 现场解析（`18` 生成 / `0` 可行，`L4_approach`）全部通过，传入规划器的候选与选出候选逐字段差为 `0.0`。
  - 同进程状态隔离：`A→B→A`、换场景 `C02→C10→C02`、换视角 `2v→1v→2v`、0 候选空缓存、抛出 `ModuleConfigError`/`UnsupportedCombinationError` 后继续运行，所有输出 SHA256 指纹与基线逐比特一致。
  - 离线真值隔离：临时目录剔除 `offline_gt*` + `sys.addaudithook` 监控，3 场景 `offline_gt` 打开尝试 `0` 次。
- **真实 GPU 前向全字段配对（新 `--out-dir` + 逐候选落盘，均 `source_kind='live_online'`，非缓存）**：
  - `EdgeGraspNet-std`（`env_edgegrasp`，`C08` 2 视，`seed=42`，`n=50`）：ID/顺序 100% 一致，`max_pos_diff=0.0 mm`，`max_approach/closing=1e-6°`，`max_width=0.0 mm`，`max_score=0.0`（`PASS`）；同环境 `verify_modular_equivalence.py` 全过。
  - `GraspGen-X Diffusion`（`env_graspgenx`，`C02` 2 视，`seed=42`，`gen/epoch_736.pth` + `dis/epoch_1056.pth`，`n=64`）：ID/顺序 100% 一致，`max_pos_diff=0.000133 mm`，`max_approach=9.5e-5°`，`max_closing=6.81e-4°`，`max_width=0.000112 mm`，`max_score=3.31e-6`（`PASS`）；披露 CUDA FP32 多步去噪微弱非结合性差异，远严于 `0.10 mm / 0.05°` 容差。同环境 `verify_modular_equivalence.py` 全过。
  - `env_curobo` 复验：`LiteSegUNet`、`VGN`、`BatchIK`、`CuRoboGraspPlanner` `verify_modular_equivalence.py` 全过。
- **双规划器同题对比（`13b_two_planners_compare.json`）**：

| 案例与抓姿 | 规划器（表示方式） | 结果 / 失败阶段 | 段数 / 最大界跳 | 除 unfold 越限 | FK 位置 / 姿态残差 | 抽出最小外净空 |
|---|---|---|---|---|---|---|
| `C02` `off_0130` | `self_grasp_planner_6d`（`waypoint_chain`） | PASS | 6 段 / `0.0 rad` | `0.0 rad` | `1.44 mm` / `0.3575°` | `24.393 mm` |
| `C02` `off_0130` | `curobo_grasp_planner`（`dense_segments`） | PASS | 6 段 / `0.0 rad` | `0.0 rad` | `0.0001 mm` / `0.0°` | `23.864 mm` |
| `C08` `edgegrasp_std_0002` | `self_grasp_planner_6d`（`waypoint_chain`） | PASS (`flip=True`) | 6 段 / `0.0 rad` | `0.0 rad` | `2.0702 mm` / `0.2959°` | `38.618 mm` |
| `C08` `edgegrasp_std_0002` | `curobo_grasp_planner`（`dense_segments`） | PASS (`flip=True`) | 6 段 / `0.0 rad` | `0.0 rad` | `0.0001 mm` / `0.0°` | `38.895 mm` |
| `C10` `off_0044` | `self_grasp_planner_6d`（`waypoint_chain`） | **REJECT** `L4_approach` | 6 段 / `0.0 rad` | `0.0 rad` | `2.6803 mm` / `0.6129°` | 进近 `-20.069 mm` |
| `C10` `off_0044` | `curobo_grasp_planner`（`dense_segments`） | **REJECT** `L4_approach` | 2 段 / `0.0 rad` | `0.0 rad` | `None`（进近失败） | `curobo_approach_plan_failed` |

> 注：`curobo_grasp_planner` 含 `unfold_from_home` 段的 `max_joint_limit_violation_rad_all = 0.3316 rad` 系起点 `q_home` 本身在 `q2/q3` 位于舒适区间外所致，进入规划空间后 `excluding_unfold = 0.0 rad`，与原设计口径一致。

### 13C　多站位观测一致性与候选库压测

- **坐标往返与多站位配准（`13c_multibase_and_store_report.json`）**：
  - 合成非单位任务系对照（平移 `(0.25, -0.18, 0.05) m`、旋转 `yaw=+27.5°`）：相机→任务→世界点往返误差 `2.29e-16 m`，SE(3) 误差 `1.11e-16`，SE(2) 底盘位姿误差 `5.55e-17 m` / `0.0 rad`。
  - `C06_multibase`（4 站位，最大底盘平移 `140.14 mm`、偏航 `16.06°`）：重叠区中位配准差 `0.249–0.281 mm`（含大视角差 `v3` 后 P90 增至 `5.0–6.0 mm`），原始世界点集与输入顺序完全无关；前序与逆序未知率微差（`0.5055` vs `0.4813`）来自局部 10 mm 占据网格锚点取首含目标帧质心引发的 `13.78 mm` 平移离散化差异；重复帧 `v0,v0` 未知率变化 `0.0`，未观测区误标空闲体素 `0` 个，目标与邻物 4 mm 体素混入 `0` 个；换底盘位姿后 `CachedProposalsGenerator` 对全部失配旧缓存均立即拒收。
  - `C10_multibase`（4 站位）：目标体素 `725 → +195 → +1 → +291`（累计 `1212`），未知率 `0.6561 → 0.5611`，目标/邻物 4 mm 混入 `0`，未知误标空闲 `0`。
- **未知率下降≠抓姿自动改善，单站位失败不删本体**：
  - `C06` 随视角由 1→4 增补，未知率由 `0.5975` 降至 `0.5055`，目标新增表面体素 `1104 → +104 → +29 → +89`（见离线可视化图 `13c_C06_*_surface_unknown.png` 与 `13c_C10_*_surface_unknown.png`），但最新站位直接规划可行数始终为 `0`；
  - 将同一候选 `C06...__ctr_0001` 跨 4 站位评估并入库：在 `v0_base_ref`、`v2_yaw_-16deg`、`v3_trans_yaw` 均为 `L2_ik` 不可达，而在 `v1_base_trans_y140`（`y=+0.140 m`）变为 `planned_ok`（`extract_clearance = 13.3 mm`，`margin = 27.56°`，未执行 PhysX 故 `physx_outcome=null`），证实单站位失败未删除候选本体。
- **候选库压测与上游 ID 审计（`test_exp13_candidate_store_and_multibase.py` 5/5 PASS）**：
  - 上游生成器实测仍输出场景局部 ID（`C02` vs `C10` 解析重叠 `4` 个，`C06` vs `C08` 重叠 `2` 个，`C02` vs `C08` `edgegrasp_std` 重叠 `150` 个），入库必须调用 `make_global_candidate_id(...)`。
  - `GraspCandidateStore` 已验证拦截跨场景/跨方法同名局部 ID、拦截近邻站位舍入碰撞（`<0.5 mm` 映射同键时报错；`precision='exact'` 可共存）、支持同站位 5 元组 `(candidate_id, base_pose_key, planner_name, branch_id, flipped_180)` 多分支与翻转共存、阻止非 PhysX 评估覆盖 `physx_pass`/`physx_fail`、`evaluation_history.jsonl` 全量往返无损，并零错误加载 `exp06` 旧库 `11,545` 候选 / `11,557` 评估。

### 13D　离线 USD 核查与单实例无头 Isaac 冒烟

- **离线 USD 单测与静态核查（`13d_usd_offline_audit.json`）**：
  - 使用 `omni.usd.libs-1.0.1` 离线 USD 环境运行 `tests.foundation.test_parallel_gripper` + `tests.foundation.test_wheel_visuals`：**11/11 PASS**（3.9 s，未弱化任何断言）。
  - 静态核查确认：`metersPerUnit=1.0`、`upAxis=Z`；6 臂关节与 `ARM_CONTROL_CFG.joint_names` 及 `kinematics_v02.urdf` 100% 映射一致；平行夹爪仅 `parallel_shape`（`convexHull`/`guide`）启用碰撞、旧 `collisions` 已失活、视觉无物理 API，左/右指滑动轴 `+Y`/`-Y`、限位 `[0, 0.043] m`、从动比 `-1.0`、开口 `2–88 mm`；腕部相机挂载链位于 `/car_with_xarm/xarm_link6/xarm_link_eef/xarm_camera_link`（相对 `link6` `(0.06746, -0.0175, 0.0237) m`）；4 个麦轮碰撞圆柱与 `merged_frames.json` 逐一匹配。
- **单实例无头 Isaac Sim 冒烟（`13d_isaac_smoke_v3/13d_isaac_smoke_report.json`，RTX 2060 空闲 99/6144 MiB，0 其余实例，`--device cpu`，总墙钟 71 s）**：
  1. **开放桌面（`open_table_50 → exp04_table50_mixed`）**：`rack_style=open_table`、`floor_height=0.50 m`、静态件 `5` 个（无顶板/侧壁/背板），`EntityRoleResolver` 角色准确（`Object/Fixture/Robot/Ground`），二次复位误差 `0.0 mm`，`SV_front_mid` 腕部 RGB-D 有效深度比 `0.40`（桌上方天空无穷远）、光轴指向 `+X`（`[0.9882, -0.0020, -0.1529]`）、目标前表面反投影 `x=1.01204 m`（较盒心 `1.050 m` 差 `-37.96 mm`，吻合半厚 `38 mm`），见 `open_table_rgbd.png`。
  2. **同实例切场验证**：关闭开放桌面 runtime 后调用 `omni.usd.get_context().new_stage()` 并重建 `SimulationRuntime(scene='constrained_shelf_35')` **成功**；确认新 stage 具备完整三层货架结构（`Ceiling`、`LeftWall`、`RightWall`、`BackWall`、`Tier1/2/3`），无开放桌面 `FloorPanel`/桌腿残留。
  3. **受限货架与公共执行器（`constrained_shelf_35 → exp04_rack35_mixed`，预选正例 `C02_shelf_simple_box`）**：实采双视 RGB-D（`valid_depth_ratio=1.0`，见 `shelf_c02_rgbd.png`）→ 零真值在线融合 → `offcenter_analytical` 生成 `38` 条、`9` 条规划可行，取首解 `off_0130` 通过全部独立 OBB 预审计后，直接调用**公共执行器 `execute_grasp_6dof`**（与历史回放器 `verify_task2c_physx_isaac.py` 明确区分，未启用任何前馈补偿）：L1–L7 全过 `PASS`（详见上文成功链，20 Hz 只读遥测落盘 `shelf_c02_telemetry_20hz.json`）。本单幕仅证明重构后的正式场景入口与公共执行链路可用，不可外推为多场景成功率。

### 13E　控制反例（7A–7B）与 F1 持物抽出模型（7F）离线复核

- **7A–7B 跟踪对齐与首处偏离定位（`13e_control_and_held_audit_v3.json`）**：
  - 信号对齐确认：`A_C02_2v` 全程 `|cmd - generated| <= 1.16e-7 rad`、`arm == raw_q`、`vel == raw_vel`，与 `FF_C02_2v` 前 120 步瞬时驱动命令 `cmd` 逐值一致（差 `0.0 rad`）；须严格区分瞬时驱动目标 `cmd` 与阶段终点 `target`（`max |generated - target| = 0.1715 rad`）。
  - `FF_C02_2v` 首处显著偏离时间线：第 0 步初态差 `0.000742 rad` / 根 `0.0795 mm`；`preopen(1..12) → transit(13..119)` 交界后，随前馈 `factor` 升至 `1.0`，**第 86 步（`t=0.7167 s`，`q3`）首次出现 `|arm_ff - arm_base| > 0.005 rad`**（`0.005964 rad`，瞬时跟踪误差 `0.006725` vs 基线 `0.000761 rad`，同步 `q3` `raw_vel=+0.00583` 与 `fd_vel=-0.04727 rad/s` 反号）；第 89/94/101 步分别跨过 `0.01/0.02/0.04 rad`；第 119 步（`t=0.9917 s`）`q3` 达 `0.080320 rad`（基线 `0.000340 rad`）触发实验保护中止。
  - 静止下垂与速度读回差异：`dry_hold`（无前馈）末 TCP `-9.941 mm`、`raw_vel vs fd_vel` RMS `0.05988 rad/s`；`ff_static`（满静态前馈）同步降至 `-0.267 mm` 与 `0.000022 rad/s`；`restored` 撤销后回落至 `-10.024 mm`（谷值 `-13.422 mm`）与 `0.05137 rad/s`。上述相关性尚不能单独分离 TGS 外力时序、迭代数与摩擦的各自因果。
- **旧保护 vs 离线候选检测器对照（阈值是否看过测试数据均已显式披露）**：

| 检测器 | 阈值看过本批回放 | 正常基线误报 FP（`0..1548`） | 撤销振荡检出（`restored`） | 首次报警相对时刻 | 展开中止提前预警（`FF_C02_2v`） | 说明 |
|---|---|---|---|---|---|---|
| `old_16f_osc_guard`（原保护） | **否**（先验冻结） | `0` | 否（**漏报 FN**） | — | 否 | 16 帧窗口过短、6 次反向过严，漏检较慢衰减振荡 |
| `cand_A_48f_hold_lowfreq_osc` | **是**（后验离线） | `0` | **是** | `+0.525 s`（步 1780） | 否（仅静止门控） | 静止命令门控 + 48 帧 `p2p>0.008 rad` 且反向 ≥2 |
| `cand_B_24f_hold_fd_rms` | **是**（后验离线） | `0` | **是** | `+0.400 s`（步 1765） | 否（仅静止门控） | 静止 24 帧沉降后 24 帧 `fd_vel` RMS `>0.025 rad/s` |
| `cand_C_motion_lag_or_vel_gap` | **是**（后验离线） | **288**（首误报步 99） | 否 | — | 是（步 99，提前 20 步） | 反证：`raw_vel - fd_vel` 在正常运动即超 `0.14 rad/s`，直接做阈值会大量误报 |
| `cand_D_pure_cmd_track_err` | **是**（后验离线） | `0` | 否 | — | **是**（步 99，`0.825 s`，提前 20 步） | 纯瞬时驱动误差 `|cmd - arm| > 0.02 rad` 连续 6 帧（正常基线最大仅 `0.00738 rad`） |

- **7F 持物模型 `extract` 段向前预测对比（实测物体位姿仅作离线诊断上限；虚拟平面不计入真实碰撞）**：

| 轨迹（`extract` 步数） | 模型 | 最大角点误差 mm | 实架最小净空 mm（@步号 / 最紧件） | 前梁最小净空 mm | 6 方向最大低估 mm（`+X / +Y / +Z / -X / -Y / -Z`） |
|---|---|---:|---|---|---|
| `self_F1_34`（567 步） | 闭合末刚性 | `86.433` | `36.969`（@1078 Floor） | `56.969` | `-20.02 / +17.01 / +2.71 / +68.40 / +8.99 / +28.17` |
| `self_F1_34`（567 步） | **微抬末更新一次**（离线上限） | **`0.445`** | **`8.968`**（@1078 Floor） | **`33.913`** | `+0.08 / +0.10 / +0.03 / +0.30 / +0.02 / +0.17` |
| `self_F1_34`（567 步） | 实测自由体 | `0.000` | `8.828`（@1079 Floor） | `33.816` | 基准 |
| `cu_F1_34`（500 步） | 闭合末刚性 | `82.908` | `36.852`（@1768 Floor） | `57.346` | `-20.62 / +14.90 / +2.75 / +66.52 / +7.72 / +24.29` |
| `cu_F1_34`（500 步） | **微抬末更新一次**（离线上限） | **`0.317`** | **`12.878`**（@1767 Floor） | **`36.825`** | `+0.01 / +0.07 / +0.00 / +0.22 / +0.01 / +0.10` |
| `cu_F1_34`（500 步） | 实测自由体 | `0.000` | `12.872`（@1701 Floor） | `36.756` | 基准 |
| `B5_F1` #48（654 步） | 闭合末刚性 | `1.904` | `37.204`（@1038 Floor） | `59.443` | `-0.36 / +0.73 / +0.07 / +0.73 / +0.67 / +1.48` |
| `B5_F1` #48（654 步） | **微抬末更新一次**（离线上限） | **`0.259`** | **`35.895`**（@1038 Floor） | **`58.150`** | `+0.05 / +0.08 / +0.01 / +0.13 / +0.07 / +0.18` |
| `B5_F1` #48（654 步） | 实测自由体 | `0.000` | `35.754`（@1038 Floor） | `58.083` | 基准 |

> 结论：第 34 名超过 `99.5%` 的相对位移在 `micro_lift` 阶段即已完成，微抬末后抽出全程近乎刚性（`<0.45 mm` 漂移）；对应 6 方向虚拟 +5 mm 平面灵敏度余隙也由闭合末模型的 `-62.13 / -23.14 mm`（前/下）恢复至 `+4.83 ~ +5.01 mm`。

### 13F　暖启动分支覆盖与仓库外 CWD CLI 复现

- **保留已知可行构型 + 补充求解 vs 完全重新优化（`13f_warmstart_and_cwd.json`）**：
  - 128-FK 多分支正例池（`102` 已知 OBB 合法端点）：`full` 在 `n=1/4/8/32` 下，完全重优化命中 `46/89/101/101` 端点（`46/97/117/127` 有效分支），保留已知构型+补充求解后均保持 **`102/102/102/102` 端点**、有效分支提升至 **`105/112/120/129`**（多分支端点 `3/9/14/18`）；`cpu` 同理由 `42/85/100/100` 端点升至 `102` 全覆盖（有效分支 `109/120/130/136`）。
  - B6 真实抓取双端池（`prior.csv` 保留 `31/32` 合法端点，淘汰 `F1_48/1/P`）：在 `n=1` 时，完全重优化仅得 `25` 端点 / `12` 同翻转双端 / **`12` 预抓→抓取可连通翻转**（`UsdCollisionValidator.check_path(q_P, q_G)` 实测），保留已知构型+补充求解升至 `31` 端点 / `15` 双端 / **`15` 可连通翻转（`+3`）**；`n=4/8/32` 均达 `39` 端点 / `19` 双端 / **`19` 可连通翻转**（缺少多分支全轨迹抽出规划记录，此处仅报告 `P→G` 连通性）。
  - **环境与开口变更重校验**：原 C02（78 mm）20/20 旧解通过；指尖附近加入 `/Observed/NewInjectedNeighbor_0` 后目标旧解被拒绝（`-15.259 mm`，共 `4/20` 失效）；加入侧壁 `/Observed/NarrowCorridorSideWall` 后，45 mm 开口通过（`+8.186 mm`）、88 mm 开口明确拒绝（`-13.314 mm`）。
- **仓库外工作目录（`/tmp/exp13_ext_cwd_*`）两 CLI 入口复现（8/8 PASS）**：
  - `mobile_manipulator.modules`：`categories --json`（12 类）、绝对 YAML 配置运行（与仓内运行结果逐候选一致，URDF/USD/RM4D 均在仓外自动解析）、仓外相对配置运行、缺环境（`curobo_grasp_planner` 显式抛 `ModuleDependencyError`）、缺缓存/权重（显式 `FileNotFoundError`）全部通过。
  - `mobile_manipulator.perception.real_offline_intake`：仓外相对 `--out-dir` 实跑 50 帧真实 D435 数据 `exit 0`、缺失目录非零退出、将 `legacy_demo_camera_only` 冒报为 `field_new_capture` 显式 `exit 2`。

---

## 复现命令与原始证据

- 完整可复现命令清单与小样本回归命令见 [COMMAND.md](../../../../launch/experiments/exp13_refactor_regression/COMMAND.md)。
- 原始产物目录：`generated/experiments/exp13_refactor_regression/20261222_1510_exp13_validation/`（含 `manifest.sha256`、`13a_history_audit.json`、`13b_*.json`、`13c_*.json/.png`、`13d_usd_offline_audit.json`、`13d_isaac_smoke_v3/`、`13e_control_and_held_audit_v3.json`、`13f_warmstart_and_cwd.json`、`exp11_verify_rerun/`）。
- Codex 原始输入错配反例：`generated/experiments/exp13_refactor_regression/20261222_145921_codex_input_0TcJ19/`。
- `exp11` 第二轮变更前受哈希保护源码快照：`generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify_src_snapshot/`（`43/43 OK`）。

---

## 复核状态与遗留问题

- **状态**：`13A–13F` 已全部完成本地执行、自动化回归测试、历史快照与当轮清单校验及统一文档检查，暂停等待 Codex 独立复核。
- **明确遗留项**：
  1. `13D` 物理冒烟仅覆盖开放桌面与货架各 1 幕及 1 次预选正例公共执行，未覆盖多物品/遮挡/邻物/cuRobo 物理批量对比；
  2. `13E` 离线候选控制检测器阈值均属后验诊断，后续若需重启控制安全监测改造，必须在未见控制回放上重新独立验证；
  3. `13E` F1 微抬末单次更新仅证明离线信息上限，尚需在线手内/视觉位姿重估方法落地；
  4. 实机现场 `nuc_static_v1` 带机械臂状态反馈采集仍待按 `exp12` 协议在实车补采。
