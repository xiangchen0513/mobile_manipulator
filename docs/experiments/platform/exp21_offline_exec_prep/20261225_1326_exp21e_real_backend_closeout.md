# exp21E 真实离线后端联通、同幕全链绑定与收口边界验收

2026-12-25 · platform · exp21_offline_exec_prep · Q4 · Q5 · Q12 · 待复核

## 结论与边界

本轮基础设施收口严格遵循 [exp21E 正式任务书](../../../handoffs/2026-12/20261224_2213_gemini_exp21e.md) 与 [exp21D 独立复核及反例](../../../reviews/2026-12/20261224_2213_exp21d_readiness.md)，先在纯 CPU 复现 Codex `probe.py` 与 `opening.py` 并完成 **E1** 三项问题修复与 CPU 预检，随后在宿主机 `ubuntu-22`（`NVIDIA GeForce RTX 2060 6 GB`，空闲 `5,639 MiB`）上使用授权的**单次离线双视 GPU 批次**，仅只读真实历史同步帧目录的 `O` 与 `F1` 原始 RGB-D，串行贯通四套隔离 conda 环境完成 **E2**（`<= 4` 个完整规划调用）与 **E3** 收口交付。**全程零 Isaac Sim、零实机/真实控制下发、零公共源码/执行器/控制保护/四份根目录长期文档/旧报告/历史归档改动、零 Git 写操作（`HEAD = 6839a1d`）；全部产出维持 `eligible_for_physical_submission = False`、`physical_executed = None`、`physical_success = None`、`real_physics_steps_advanced = 0`、`replay_mode = "historical_real_capture_replay"`。**

核心回答（对应任务书末段 3 项问题）：

1. **真实后端在哪一级跑通，在哪里停止？**
   - **S1–S7 全部真实后端在一个统一入口下完整跑通，并在 S8 门控以零格式错、零下发正确停止（S9–S10 未启动物理执行）：**
     - `S1`（CPU）：直接只读 `exp18` R4 原始 `O` 与 `F1` 同步帧并分离源采集 ID（`source_capture_run_id = exp18b_20261224_162102_28b0de44`）与本次处理 ID（`processing_run_id = exp21e_real_of1_20261224_222500`），通过 `verify_synchronized_frame_npz_roundtrip` 与 `verify_multiframe_capture_sequence`，`O→F1` 底盘实测漂移 `0.878 mm / 0.0674°`；
     - `S2`（`env_vision_seg` + CPU 过滤）：YOLOE broad `mug` 全新推理（`O`: `conf=0.9351, 14,122 px`；`F1`: `conf=0.6723, 27,044 px`；退出码 `0`, `8.645 s`, PyTorch 峰值 `191.75 / 396.0 MB`），CPU 本体深度过滤与跨视身份核验通过（`same_target=True`, 双视目标点云 `38,130` 点）；
     - `S3`（`env_nvblox`）：按固定 `O→F1` 顺序全新构建单张 B2 ESDF 地图（有效体素 `84,672`, `map_version_hash = f8e697e6c17a328f`, 退出码 `0`, `4.403 s`, PyTorch 分配 `9.39 MB`，注：nvblox C++ 原生显存不计入 PyTorch 分配器）；
     - `S4`（`env_edgegrasp`）：EdgeGraspNet ckpt-180（`seed=42`）+ 15G 固定前筛（`raw=200 -> L1=200 -> col=124 -> rm4d=16 -> sel=4`：`0002`, `0025`, `0037`, `0045`；退出码 `0`, `8.432 s`, PyTorch `436.76 / 662.0 MB`）；
     - `S5`（`env_curobo`）：仅载入 37 件 C06 已知静障盒 + 预测目标代理盒（**不含 B2 ESDF**），从 `F1` 实测状态对 4 个候选各调用一次 `plan_grasp`（退出码 `0`, `23.469 s`, PyTorch `184.25 / 212.0 MB`）：`0002` 与 `0045` 在 `L3_transit_pregrasp` 失败，`0025` 在 `L4_micro_lift` 失败，仅 **`edgegrasp_std_0037`** 生成完整 5 段轨迹（`6.292 s`, `obb_ok=True`）；
     - `S6–S7`（CPU 120 Hz）：对 `0037` 真实执行 `20D` 语义与输入绑定（`valid=True`，使用真实 `GraspPose6D` 与 `obs_corrected`）、固定 DP 简化与规范化载荷原位全量 120 Hz 重核（`2,082` 步 / `17.350 s` 命令生成，`skipped_via_points=0`, `independent_geom_ok=True`, 四口径出界 `+40.07 ~ +45.19 mm`, 外抬 `120.0 mm`, 进指掌距 `+8.68 mm`, 预开指垫 `0` 命中），但 B2 后验核验独立检出 **`CONFIRMED_CONFLICT`**（微抬联合盒 15 轴 SAT 直接重叠 **`120/121`** 步、持物球直接重叠 `103` 次，且与图外/未知/不一致证据不足并存）；
     - `S8`（CPU 门控）：全部 4 个候选均在 S8 正确停止，**零格式错（`s8_zero_format_errors=True`）、零下发（`s8_dispatched_commands_count=0`）**；`0037` 仅因 `CONFIRMED_CONFLICT`、微抬联合盒直接重叠（`ml=120, ext=0`）与真实回放默认无许可而被阻断。
2. **Codex `21D` 复核指出的三个问题分别有何新证据？**
   - **问题 1（同幕绑定贯穿）**：在 [exp21e1_fixes_and_opening_audit.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21e1_fixes_and_opening_audit.py) 与 [exp21e2_real_backend_pipeline.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21e2_real_backend_pipeline.py) 中分离 `source_capture_run_id` / `processing_run_id`，通过重算磁盘文件与数组内容摘要打通 S1–S7。`11/11` 项同幕负例/基准测试全部通过（含 `F0` 改名冒充 `F1`、`../` 越权路径、S2 异幕 `processing_run_id`、S2 改点云仅重算外层摘要、S2 同名文件替换、S3 换序 `F1→O`、S4 异幕 `source_capture_run_id`、S5 错候选与错地图摘要、S5 改起点关节仅重算外层摘要、S5 加载冻结计划），**全部在首个可发现阶段停止且下游阶段调用计数严格为 `0`**；真实 E2 路径强制执行 `20D` 真实 `grasp`/`obs_corrected` 绑定并全部通过。
   - **问题 2（连续保持证据与四维判定解耦）**：`evaluate_episode_posthoc_21e` 逐行核对实际 `dt`（`1/120 s ± 2e-4 s`）、物理步号严格 `+1`、有限性、双幕 ID、接触实体与阶段起止，要求完整连续 `>= 240` 拍，并将结论拆为 `workflow_completed`、`mechanical_hold_ok`、`target_identity_linked`、`category_grasp_success` 四项。`10/10` 项正反例全部通过：彻底封堵 Codex `probe.py` 的首尾 2 条（`P02`）、重复拍（`P03`）、缺拍（`P04`）、时间跳变（`P05`）、居中 `NaN`（`P06`）、行内换物（`P07`）、未关联目标身份（`P08`：`mechanical_hold_ok=True` 但 `target_identity_linked=False, category_grasp_success=False`）、`60 mm` 滑落（`P09`）与类别未证（`P10`），同时保留完整 240 拍显式关联正例（`P01`）；另补齐在线步长连续性核查 `verify_online_execution_dt_continuity_21e`。
   - **问题 3（方式 B 持续闭合开度与名义开度差异）**：在冻结 `0035`/`0037` 进指末固定姿态 `q_app[-1]` 复用 20D `<= 2 mm` 离散步长规则，补算名义开度（`39.34 mm` / `33.81 mm`）至 `2.0 mm`（`g=0.0`，闭空阈值 `g=0.05` 对应 `6.3 mm`）的几何与真实公共球体积核验（`0035`: `20` 步, 间隔 `1.9653 mm`, `geom_ok=True`, 夹指球体积 `0` 直接重叠 / `265` 不一致 / `348` 未知 / `216` 自由；`0037`: `17` 步, 间隔 `1.9881 mm`, `geom_ok=True`, 夹指 `0` 直接重叠 / `217` 不一致 / `283` 未知 / `153` 自由）。同时明确**局限性**：该扫描仅覆盖进指末固定姿态，严禁推定持物三段在任意中间受阻开度均已覆盖；并实装微抬前实际受阻开度偏差门控 `check_actual_closing_opening_vs_nominal_before_micro_lift`（偏差 `> ±3.0 mm` 时中止或以实测开度现场重核，`4/4` 策略单测通过）。
3. **剩余障碍中，哪些属于实现错误，哪些需要研究与系统层面的传感/工作区假设决策？**
   - **已清零的工程/实现错误（基础设施阶段收口完毕）**：`SimulationRuntime` 真实接口形状不匹配、虚构宿主字段、`21C2` 计划字段格式错、缺段/缺 SAT 误判、跨幕产物混入、首尾时间差冒充连续保持、居中 `NaN` 被 `min()` 忽略、未关联目标身份仍报总体成功，均已在 `21D`/`21E` 修复并由纯 CPU 自动化测试锁死。
   - **尚待接入但属明确工程集成项（非算法缺陷）**：① 同幕复用单一 `SimulationRuntime` 实例并在 S1→S9 等待期维持 `F1` 态与显存余量检查；② 将微抬前受阻开度偏差门控与 `evaluate_episode_posthoc_21e` 接入未来实际运行循环；③ 公共 `InProcessCommands.cancel_commands()` 缺乏按 `command_id` 细粒度取消（目前由独占控制与退让策略规避）。
   - **需要传感、建图与工作区假设决策的根本研究/系统障碍（不可靠改阈值或删格解决）**：
     1. **微抬联合盒与 B2 地图的跨视边界耦合冲突**（E2-3 新结果自动反投影实证，未预设旧两格）：全新 O→F1 管线独立在 `0037` 微抬首拍 `t=0` 检出两格 **`[40,46,11]`**（`raw_esdf=-0.0 mm`, `locally_credible=True`）与 **`[42,45,11]`**（`raw_esdf=-22.361 mm`, `locally_inconsistent=True`），两格均在 `99/120` 拍**格心直接落入联合持物 OBB 内部**（仅 `21/120` 拍为盒角/面 SAT），且各自在一个视角位于 YOLOE 预测掩膜外缘仅 **`+1.0 px`** 处（`[40,46,11]` 在 F1 掩膜外 `1.0 px`、O 掩膜内 `2.24 px` 且深度差 `-0.18 mm`；`[42,45,11]` 在 O 掩膜外 `1.0 px` 且深度差 `+20.47 mm`、F1 掩膜内 `11.7 px`），需要从三维目标/环境解耦或表面体素建模本源决策；
     2. **局部 `0.80×0.80×0.60 m` 地图视域与腕部盲区**：底盘与 `link1`–`link3` 100% 在图外、`link4` 约 `62.4%` 球心在图外、`link6` 仍有 `580` 次球体越界，腕部/夹指存在大量未知与不一致体素，需要决定“受控已知静障假设”还是“新增后臂/底盘外部传感 + 主动补观”；
     3. **在线目标跟踪与接触力传感缺失**：全传感模式缺少在线目标跟踪器（无法在线验证保持期出界/抬升及关联接触实体与预测目标），且仿真接触对仅提供路径身份而非真实夹持力。

## 问题、对照与判据

1. **只读真实历史回放与严格零泄漏**：E2 仅读取 `generated/experiments/exp18_sync_observation/20261224_154500_exp18_r4_complete/18b/frames/` 下的 `O_15g_left_oblique_top0.npz` 与 `F1_SV_front_mid.npz`，严禁读取 `F0`、`posthoc_only_sim_gt_state.json` 及任何 `18c/`、`20b/`、`20c/`、`21*` 历史缓存；不改写源帧 `capture_run_id`。
2. **盒体规划 vs B2 后验核验显式分离**：`env_curobo` 的 `CuRoboGraspPlanner` 仅加载 37 件 C06 已知静态货架盒 + 聚类观测障碍盒（`0` 个）+ 预抓阶段预测目标代理盒，不含 B2 三维 ESDF；全部 B2 冲突与覆盖证据均在 S6–S7 由纯 CPU 独立重算产生。
3. **E2-3 反投影归因中立原则**：不预设旧两格为目标、不做二维掩膜膨胀抹障碍、不把未知转为自由、不调换 `O→F1` 融合顺序。

## 配置、版本、数据划分与预算

- **宿主机与算力**：`ubuntu-22`、`NVIDIA GeForce RTX 2060`（`6,144 MiB` 总显存，批前空闲 `5,639 MiB` / 已用 `100 MiB`，0 残留计算进程；批后恢复 `5,639 MiB` 空闲 / 0 进程）。
- **代码基线与快照**：Git 分支 `research/active-view-ppo`，`HEAD = 6839a1d`（零 Git 写操作）；改前快照位于 `generated/experiments/exp21_offline_exec_prep/20261224_222500_exp21e_real_backend_closeout/pre_edit_snapshot/`（21 份文件）；公共核心源码、既有 `exp21A`–`21D` 全部 Python 脚本与单测、旧报告及全部 24 份历史冻结归档零改动。
- **离线 GPU 批次预算实测（串行退出释放）**：

| 阶段 | 隔离环境 | 退出码 | 实际墙钟耗时 | PyTorch 峰值分配 / 预留显存 | 关键产出与摘要 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `S1` 同步帧回读 | `cpu_host` | `0` | `< 0.1 s` | `0 MB` | `source_capture_run_id=exp18b_20261224_162102_28b0de44`，漂移 `0.878 mm / 0.0674°` |
| `S2` YOLOE + 本体过滤 | `env_vision_seg` + CPU | `0` | `8.645 s + 0.655 s` | `191.75 / 396.0 MB` | `O`: `14,122 px (0.9351)`；`F1`: `27,044 px (0.6723)`；双视点云 `38,130` 点 |
| `S3` B2 建图 (`O→F1`) | `env_nvblox` | `0` | `4.403 s` | `9.39 / 22.0 MB`（仅 PyTorch） | 有效体素 `84,672`，`map_version_hash = f8e697e6c17a328f` |
| `S4` 抓姿候选 | `env_edgegrasp` | `0` | `8.432 s` | `436.76 / 662.0 MB` | `raw=200 -> col=124 -> rm4d=16 -> sel=4` (`0002`, `0025`, `0037`, `0045`) |
| `S5` 完整抓取规划 | `env_curobo` | `0` | `23.469 s` | `184.25 / 212.0 MB` | `4/4` 预算内调用，`1/4` (`0037`) 生成完整 5 段（仅盒体场景，无 ESDF） |
| `S6–S8` 简化/120 Hz 核验/门控 | `cpu_host` | `0` | `20.5 s` | `0 MB` | `0037` 全量 120 Hz 重核 `CONFIRMED_CONFLICT`，4/4 候选零格式错、零下发 |

## 样本、分母、结果与异常

### 1. E1 三项修复汇总（全部纯 CPU 通过）

- **S1–S5 同幕绑定负例套件（`11/11` 通过）**：`N00` 合法全链通过；`N01`（F0 改名冒充 F1）与 `N02`（`../` 越权路径）在 S1 拦截且 `S2–S5=0`；`N03`（S2 异幕 `processing_run_id`）、`N04`（S2 改点云仅重算外层摘要）、`N05`（S2 同名替换磁盘掩膜）在 S2 拦截且 `S3–S5=0`；`N06`（S3 换序 `F1→O`）在 S3 拦截且 `S4–S5=0`；`N07`（S4 异幕 `source_capture_run_id`）在 S4 拦截且 `S5=0`；`N08`（S5 错候选与错地图）、`N09`（S5 改 `q_start` 仅重算外层摘要）、`N10`（S5 加载冻结计划）均在 S5 拦截。
- **严苛 120 Hz 连续保持与四维解耦事后评测（`10/10` 通过）**：完整复现并拦截 `P02` 首尾 2 条、`P03` 重复拍、`P04` 缺拍、`P05` 时间跳变、`P06` 居中 `NaN`、`P07` 持物行换物、`P08` 目标身份未关联、`P09` `60 mm` 滑落、`P10` 类别未证，并保留 `P01` 完整 240 拍关联正例。
- **方式 B 开度差异与 `2.0 mm` 公共球体积补算（`4/4` 策略单测通过）**：`0035`（`39.34 -> 2.00 mm`, `20` 步, 步距 `1.9653 mm`）与 `0037`（`33.81 -> 2.00 mm`, `17` 步, 步距 `1.9881 mm`）在进指末固定姿态几何均通过、夹指球体积 `0` 直接重叠，但存在 `265/217` 次不一致与 `348/283` 次未知，且严禁外推至持物运动三段。

### 2. E2 真实 `O→F1` 端到端逐候选结果（4/4 候选全部零下发）

| 排名 | 候选 ID | `S5` 完整 5 段 | 失败阶段 / 核验裁决 | 20D 真实绑定 / 几何 | 120 Hz 步数 / 生成时长 | 微抬 / 抽出 / 外抬联合盒重叠 | `S8` 格式错 / 下发数 |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | `edgegrasp_std_0002` | `0/5` | `L3_transit_pregrasp` (`NOT_TESTED`) | 未测 | — | — | 无 / **`0`** |
| 2 | `edgegrasp_std_0025` | `2/5` | `L4_micro_lift` (`NOT_TESTED`) | 未测 | — | — | 无 / **`0`** |
| 3 | `edgegrasp_std_0037` | **`5/5`** | **`CONFIRMED_CONFLICT`**（直接冲突与缺证并存） | `20D=True` / `geom=True` | `2,082` / `17.350 s` | **`120/121`** / `0/562` / `0/262` | **零格式错** / **`0`** |
| 4 | `edgegrasp_std_0045` | `0/5` | `L3_transit_pregrasp` (`NOT_TESTED`) | 未测 | — | — | 无 / **`0`** |

### 3. E2-3 新结果 `0037` 首次微抬冲突反投影归因（未预设旧两格）

| 命中体素 `[i,j,k]` | 世界坐标 (m) | 原始 ESDF / 可信状态 | 首次相交 / 格心入盒 vs 盒角 SAT | `O` 帧反投影（深度差 / 掩膜边距） | `F1` 帧反投影（深度差 / 掩膜边距） |
| :---: | :---: | :---: | :---: | :--- | :--- |
| `[40, 46, 11]` | `[1.055, 0.065, 0.535]` | `-0.0 mm` / `credible=True` | `t=0 (0.0 s)`；`99` 格心入盒 / `21` 仅 SAT | 掩膜内 `-2.24 px`，`Δz=-0.18 mm`（目标表面） | 掩膜外 **`+1.00 px`**，`Δz=-75.29 mm`（前方不一致） |
| `[42, 45, 11]` | `[1.075, 0.055, 0.535]` | `-22.361 mm` / **`inconsistent=True`** | `t=0 (0.0 s)`；`99` 格心入盒 / `21` 仅 SAT | 掩膜外 **`+1.00 px`**，`Δz=+20.47 mm`（边缘漏覆盖） | 掩膜内 `-11.70 px`，`Δz=-80.33 mm`（目标表面） |

### 4. E3 从 RGB-D 到 S8 门控流水线图

![exp21E 真实 O→F1 RGB-D 到 S8 门控完整离线后端链路](../../../../generated/experiments/exp21_offline_exec_prep/20261225_133000_exp21e_real_backend_closeout/viz/exp21e_rgbd_to_gate_pipeline.png)

### 5. 未来单幕同实例复用与受控单幕最少剩余条件（本轮不启动仿真）

- **同一 `SimulationRuntime` 实例复用与 `F1` 状态保持**：主进程常驻唯一 `SimulationRuntime` 实例（`isaac_sim_python`）；S1 同步采完 `O→F1` 后不关闭不重置（保持 `reset_generation` 恒定），推荐暂停 `runtime.step()` 并在恢复执行前核验 `robot_state()` 与 F1 快照零漂移（`|dq|<=1e-3 rad, |dxy|<=1 mm`）；若等待期必须推进物理步，则持续下发冻结 F1 目标与 120 Hz 公开驻车速度、独立记录 `wait_period_physics_steps` 与连续 JSONL 日志，一旦超漂移 `20 mm / 3°` 或保护触发即中止。
- **单卡显存余量检查**：本机 RTX 2060 总显存 `6,144 MiB`，Isaac Sim 常驻即占 `~2.8–3.5 GB`，顺序唤起 `env_vision_seg` / `env_nvblox` / `env_edgegrasp` / `env_curobo` 前必须以 `nvidia-smi` 实查空闲显存 `>= worker_required_mb + 600 MB`，不足则拒启并迁至实验室 `8 GB (3070 Ti)` 或 `24 GB (3090)` 服务器。
- **下一次受控单幕仍缺的最少条件（5 项）**：① Codex 书面批准受控已知 37 静障单目标范围声明（严禁标称全传感自主）；② 对微抬联合盒与 B2 直接重叠（`120/121`）作出明确决策（根治或书面界定受控范围，严禁删格/改阈值）；③ S9 闭合后微抬前实装 `check_actual_closing_opening_vs_nominal_before_micro_lift`；④ 核验同驻 Isaac + GPU 子进程的宿主显存余量；⑤ S10 强制接入 `evaluate_episode_posthoc_21e` 四维评测。

## 复现命令与原始证据

完整复现命令见 [COMMAND.md](../../../../launch/experiments/exp21_offline_exec_prep/COMMAND.md) 第 13–15 节。最短命令：

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
# 1) 纯 CPU 定向单测（exp21D + exp21E，10 项）
PYTHONPATH=. MPLCONFIGDIR=/tmp/mpl_exp21e OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B -m unittest -v tests/perception/test_exp21d_runtime_and_entry.py tests/perception/test_exp21e_real_backend_closeout.py

# 2) 只读核验最终冻结归档清单与文档检查
(cd generated/experiments/exp21_offline_exec_prep/20261225_133000_exp21e_real_backend_closeout && sha256sum -c --quiet manifest.sha256)
python3 -B tools/manage_docs.py check
```

原始冻结归档（`eligible_for_physical_submission = False`）：
- 最终冻结目录：[20261225_133000_exp21e_real_backend_closeout](../../../../generated/experiments/exp21_offline_exec_prep/20261225_133000_exp21e_real_backend_closeout/)
- 总览与子报告：[21e_complete_report.json](../../../../generated/experiments/exp21_offline_exec_prep/20261225_133000_exp21e_real_backend_closeout/21e_complete_report.json) · [e1_fixes_and_opening_report.json](../../../../generated/experiments/exp21_offline_exec_prep/20261225_133000_exp21e_real_backend_closeout/e1_fixes_and_opening_report.json) · [e2_real_offline_backend_report.json](../../../../generated/experiments/exp21_offline_exec_prep/20261225_133000_exp21e_real_backend_closeout/e2_real_offline_backend_report.json) · [e3_future_single_episode_protocol.json](../../../../generated/experiments/exp21_offline_exec_prep/20261225_133000_exp21e_real_backend_closeout/e3_future_single_episode_protocol.json) · [worker_logs.json](../../../../generated/experiments/exp21_offline_exec_prep/20261225_133000_exp21e_real_backend_closeout/worker_logs.json)
- 清单与改前快照：[manifest.sha256](../../../../generated/experiments/exp21_offline_exec_prep/20261225_133000_exp21e_real_backend_closeout/manifest.sha256) · [pre_edit_manifest.json](../../../../generated/experiments/exp21_offline_exec_prep/20261224_222500_exp21e_real_backend_closeout/pre_edit_snapshot/pre_edit_manifest.json)
- 新增实验脚本与单测：[exp21e1_fixes_and_opening_audit.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21e1_fixes_and_opening_audit.py) · [worker_21e_gpu_stages.py](../../../../launch/experiments/exp21_offline_exec_prep/worker_21e_gpu_stages.py) · [exp21e2_real_backend_pipeline.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21e2_real_backend_pipeline.py) · [test_exp21e_real_backend_closeout.py](../../../../tests/perception/test_exp21e_real_backend_closeout.py)

## 复核状态与遗留问题

- **状态**：`待复核`（基础设施收口实验完成即停，等待 Codex 独立技术复核，不启动 Isaac Sim 或自动追加任务）。
- **结论定位**：真实 `O→F1` 原始 RGB-D 到 S8 门控的四环境离线后端全链已完整贯通并可复现，明确界定了工程实现边界（已收口）与传感/建图/工作区假设边界（待研究与系统决策）。
