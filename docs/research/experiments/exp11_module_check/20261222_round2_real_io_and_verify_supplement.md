# `exp11_module_check` 第二轮补充验证报告 · 实机只读接入与离线验收补强

- **验证日期**：2026-12-22
- **代码基线**：本地重构前备份 `76b410c` 之上的方案 C 改进版工作区（保留全部首轮 `exp11` 产物、历史清单与 `real_io_nuc.tar.gz`，零修改 `sim/runtime.py`、冻结执行器、`CarNav`、`third_party/` 与 `../curobo_mapping_demo`）
- **关联文档**：[续接任务书](../../20261222_gemini_post_refactor_real_io.md) · [实机早期验证方案](../../20261222_real_hardware_plan.md) · [real_io 说明](../../../mobile_manipulator/real_io/README.md) · [模块与场景使用指南](../../20261222_module_guide.md) · [首轮等价性报告](20261222_modular_equivalence_report.md)
- **本轮独立产物目录**：
  - 实机服务器端离线点云与可视化：[generated/real_io/20261222_server_offline_verify/](../../../generated/real_io/20261222_server_offline_verify/)
  - 第二轮验证 JSON 与新校验清单：[generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify/](../../../generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify/)

---

## 一、核心结论总览

| 维度 | 核心结果 | 证据产物 |
|---|---|---|
| **A. 实机只读接入与模块目录** | `scene_io` 显式区分 4 类观测来源（`sim_online_capture` / `sim_data_replay` / `real_online_capture` / `real_data_replay`）并与 `offline_gt_only` 隔离；NUC 采集入口标为 `standalone_only`、`unverified`（真机未测），回放入口标为 `readonly_replay`、`verified_base_env`；基础环境查目录零 ROS/Isaac/Torch/CUDA 导入 | [inputs.py](../../../mobile_manipulator/scene/inputs.py) · [round2_cpu_report.json](../../../generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify/round2_cpu_report.json) |
| **A. NUC 独立包与 AST 解耦** | `real_io_nuc.tar.gz` 临时解压运行通过且与 `mobile_manipulator/real_io/` 字节一致；`real_io.check_offline` 合成 ROS 消息 **3/3 OK**；8 个核心研究包零强 ROS/Isaac 依赖（仅披露 `vgn.py:50` 位于 `try/except ImportError` 的可选 `rospy` 空桩保护） | [real_io_nuc.tar.gz](../../../generated/real_io/20261222_readonly/real_io_nuc.tar.gz) · [round2_cpu_report.json](../../../generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify/round2_cpu_report.json) |
| **A. 真实 RGB-D 录像离线验证与可视化** | 显式传入 `../curobo_mapping_demo` 两组 50 帧真实 D435 录像均通过整组校验、光学系 `backproject` 点云生成，产出二进制彩色 PLY、无损 RGB/深度 PNG 与离线交互 3D HTML；合成 `nuc_static_v1`（仅相机 / 含停稳臂反馈）与 8 类损坏/非法反例全部精准通过/拦截 | [abc_20261203_175952_f0000_optical_viewer.html](../../../generated/real_io/20261222_server_offline_verify/abc_20261203_175952_f0000_optical_viewer.html) · [abc_20261203_181103_f0000_optical_viewer.html](../../../generated/real_io/20261222_server_offline_verify/abc_20261203_181103_f0000_optical_viewer.html) · [synthetic_nuc_static_v1_summary.json](../../../generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify/synthetic_nuc_static_v1_summary.json) |
| **B. 历史基础测试核查与补测** | 在 `76b410c` 与当前工作区同口径复跑证实：`test_contact_policy`（16 子用例）、`test_dynamic_occluder`（1 项）、`test_configuration`（1 项 `extra_data_types`）均为 `76b410c` 原有失败，**0 项新回归**；不弱化旧测试、不改生产代码，新增独立补测使基础 Python 离线单测达 **98/98 OK**，`env_curobo` `ParallelConfigurationTests` **4/4 OK** | [test_scene_roles_and_config_extensions.py](../../../tests/foundation/test_scene_roles_and_config_extensions.py) · [test_real_io_replay.py](../../../tests/perception/test_real_io_replay.py) |
| **B. 抓姿严格等价判据与反例证明** | 新建 [equivalence_checks.py](../../../launch/experiments/exp11_module_check/equivalence_checks.py) 覆盖 ID、顺序、位置、双轴方向、夹宽、评分、5 项可选字段存在对称、元信息及 `NaN/Inf`/零模向量检查；17 类等数量合成反例 **17/17 精准拦截**；CPU 解析法与 VGN CPU 实跑全字段 **0.0** 差；首轮 Edge/GraspGen-X 记录指标均在严格容差内 | [test_equivalence_checker_counterexamples.py](../../../tests/integration/test_equivalence_checker_counterexamples.py) · [round2_cpu_report.json](../../../generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify/round2_cpu_report.json) |
| **B. cuRobo 分段端点与 OBB 配对** | 小样本复跑 3 例 cuRobo 规划器并与 Stage 0 全字段配对：离散结局、`curobo_stage_status`、6 段长度全部全等；分段端点最大差 **`0.0` / `8e-7` / `6e-7 rad`**；4 阶段独立 15 轴 OBB 审计 `samples_checked`/`closest_*_pair` 全等，净空最大差 **`0.000505 mm`**。明确区分未保存的中间稠密路点与待测的 Isaac/物理项 | [round2_curobo_small_report.json](../../../generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify/round2_curobo_small_report.json) |
| **清单与零覆盖核查** | 首轮 `20261222_post_refactor_verify/manifest.sha256` 与 15 份历史校验清单全通过零改动；本轮新增独立清单 `20261222_post_refactor_round2_verify/manifest.sha256` 自检通过 | [manifest.sha256](../../../generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify/manifest.sha256) |

---

## 二、任务 A：实机只读输入接入与服务器端离线处理

### 2.1 两组真实 D435 RGB-D 录像离线实测结果

样例目录仅通过命令行参数显式传入，项目主包 `mobile_manipulator/` 不包含对兄弟目录 `../curobo_mapping_demo` 的任何运行时依赖。两组数据均采用 `legacy_demo_camera_only` 格式（每组 50 帧、无 `complete.json`、无机械臂反馈），内参均为实车标定 `fx=610.18, fy=610.83, cx=314.69, cy=247.34`，坐标系严格保持 `camera_color_optical_frame`（`+X` 右、`+Y` 下、`+Z` 前，单位米）。

| 录像标识 | 帧数 / 时长 | 标定与会话 | 有效深度中位占比 | `max_rgb_depth_delta_ms` | `frame_0000` 光学系点数 | 深度 Z 分位 `min/p50/p95/max (m)` | 10 帧像素深度标准差 `中位/P95 (mm)` | 机械臂反馈 |
|---|---:|---|---:|---:|---:|---|---|---|
| `abc_20261203_175952` | 50 / 11.21 s | `f8a03072bbbf8315:f8a03072bbbf8315` · `c55ef337...` | `94.00%` | `0.0 ms` | `288,906` | `0.368 / 0.633 / 0.783 / 0.822` | `1.14 / 2.73` | 无（`0` 帧） |
| `abc_20261203_181103` | 50 / 13.28 s | `f8a03072bbbf8315:f8a03072bbbf8315` · `673caed9...` | `86.35%` | `0.0 ms` | `265,281` | `0.154 / 0.431 / 0.730 / 1.060` | `0.46 / 2.17` | 无（`0` 帧） |

**实拍图像与深度可视化人工核查现象**（基于已生成的无损 RGB/深度 PNG）：
- `abc_20261203_175952`（俯拍实验室瓷砖地面）：日光灯带在光滑瓷砖上造成局部高光反光空洞，画面底部边缘可见实车平行夹指近距阴影区（对应深度无效黑区）；
- `abc_20261203_181103`（俯拍桌面 5 枚测试几何块：蓝/绿/黑方块 + 竖/横红圆柱）：5 枚目标块轮廓清晰，10 帧像素深度标准差中位仅 `0.46 mm`，但物体左侧沿立体基线方向呈现典型 D435 双目遮挡阴影空洞，画面底部边缘亦可见两片夹指局部入镜。提示后续实机分割与点云清洗需显式处理夹指自遮挡区与边缘空洞。

**可视化与统计产物（零网络本地打开）**：
- `175952`：[交互 3D HTML](../../../generated/real_io/20261222_server_offline_verify/abc_20261203_175952_f0000_optical_viewer.html) · [彩色 PLY](../../../generated/real_io/20261222_server_offline_verify/abc_20261203_175952_f0000_optical.ply) · [RGB PNG](../../../generated/real_io/20261222_server_offline_verify/abc_20261203_175952_f0000_rgb.png) · [Depth PNG](../../../generated/real_io/20261222_server_offline_verify/abc_20261203_175952_f0000_depth.png) · [统计 JSON](../../../generated/real_io/20261222_server_offline_verify/abc_20261203_175952_f0000_summary.json)
- `181103`：[交互 3D HTML](../../../generated/real_io/20261222_server_offline_verify/abc_20261203_181103_f0000_optical_viewer.html) · [彩色 PLY](../../../generated/real_io/20261222_server_offline_verify/abc_20261203_181103_f0000_optical.ply) · [RGB PNG](../../../generated/real_io/20261222_server_offline_verify/abc_20261203_181103_f0000_rgb.png) · [Depth PNG](../../../generated/real_io/20261222_server_offline_verify/abc_20261203_181103_f0000_depth.png) · [统计 JSON](../../../generated/real_io/20261222_server_offline_verify/abc_20261203_181103_f0000_summary.json)

### 2.2 合成 `nuc_static_v1` 兼容性与损坏反例验证

无真机采集时，使用显式标注 `source_label='synthetic_real_io_fixture'` 的合成夹具验证（详见 [test_real_io_replay.py](../../../tests/perception/test_real_io_replay.py) 与 [synthetic_nuc_static_v1_summary.json](../../../generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify/synthetic_nuc_static_v1_summary.json)）：
1. **仅相机 `nuc_static_v1`（3 帧）**：校验 `complete.json` 一致、原始整数纳秒时间戳与双 `CameraInfo` 保留、`arm_feedback_present=False`，请求 `stationary_arm_feedback_inspection` 及所有世界系/抓姿/规划阶段均抛出 `UnsupportedCombinationError`；
2. **含停稳机械臂反馈 `nuc_static_v1`（3 帧，`--with-arm`）**：保留 6 轴关节名 `xarm_joint1..6`（单位 `rad`）、`pose_mm_rad`、`tcp_offset_mm_rad`、`feedback_age_at_pair_ms`，显式标记 `sdk_report_time_basis='NUC monotonic reception, not exposure'` 与 `exposure_sync_guaranteed=False`；放行 `stationary_arm_feedback_inspection`，仍阻断世界系融合/分割/抓姿/规划；
3. **8 类损坏与非法反例全拦截**：缺 `complete.json`、`nuc_static_v1` 缺中间帧、旧格式帧号缺口、`complete.json` 帧数不匹配、帧间混会话 `session_id`、帧间内参变化、时间戳非递增、以及 `mock=True / connected=False / stationary=False / error!=0 / queued!=0 / stale>100ms / NaN joints` 与非法 `source_label` 全部显式抛 `ValueError`。

### 2.3 未来实机输入接入下游研究模块的接口边界与缺口清单

`mobile_manipulator/perception/real_replay.py::require_real_observation_for_stage` 已将下列边界固化为显式门控，严禁以仿真真值、单位矩阵外参、零关节角或 `online_replay.py` 的 `IdealSimBasePoseProvider`/受控掩膜静默补齐：

| 下游阶段 | 现有研究模块 | 当前实机输入可否进入 | 尚缺的必要信息与校验前提 | 禁止的伪补齐行为 |
|---|---|---:|---|---|
| **相机光学系质量检查与 3D 点云** | `real_io.records` + `perception.rgbd.backproject` + `viz.real_pointcloud_viewer` | **已放行** | 仅需已校验的 `RGBDFrame`（无畸变针孔 `K`、对齐米制深度、整数纳秒时间戳） | 不得在未确认畸变时擅自清零 `D` |
| **停稳关节/位姿读回检查** | `real_io.records.stationary_feedback` + `real_replay` | **仅 `--with-arm` 放行** | 同机非 mock、已连接、无错、无排队、`stationary=True`、年龄 `≤100 ms` | 不得补零关节角；停稳快照不得宣称曝光时刻同步 |
| **世界/基座系多视角融合与局部建图** | `perception/unified_local_env.py` · `perception/multiview_fusion.py` | **阻断** | ① 经跨视角标定板复核的 `T_end_optical`（末端定义须与 FK 一致）；② 机械臂正运动学 `T_armbase_end(q)` 及基座安装变换；③ 固定底盘标定或真实局部位姿 `T_world_base`；④ 真实目标/障碍掩膜 | 严禁以 `I_4` 单位矩阵充当 `T_world_optical` 或套用 `IdealSimBasePoseProvider` |
| **目标分割与掩膜** | `perception/segmentation.py` | **阻断** | 人工标注测试掩膜（显式标来源）或经实拍域验证的在线分割模型 | 严禁套用仿真实例真值或 `obs_replay_v1` 受控掩膜 |
| **6-DoF 抓取候选生成与四阶段评估** | `grasping/generators/` · `grasping/interface.py` | **阻断** | 上述世界/基座系目标与障碍点云 + 实测桌面/货架支撑面高度 `floor_z_m` 与静态碰撞盒 `static_box_specs` | 严禁混用仿真默认桌面高度或未校准夹爪坐标约定 |
| **运动学求解与完整抓取轨迹规划** | `kinematics/ik.py` · `planning/grasp_planners.py` | **阻断** | 核验真机 xArm6 型号/安装变换、法兰 vs 控制器 TCP vs 抓取中心三者关系、实测起始关节角 `q_start`、实测静态碰撞体及独立安全审计 | 严禁把仿真固定高度偏差或第七批前馈直接套到真实控制器 |

---

## 三、任务 B：exp11 离线验证补强

### 3.1 历史基础测试与全套分类离线测试四类区分矩阵

在重构前备份提交 `76b410c`（临时只读 `git archive` + 链接 `assets/`）与当前工作区同口径复跑核验，严格区分**已通过 / 历史既有失败 / 未测（缺 `pxr` 或 `torch`）/ 新回归**：

| 测试目录 / 文件 | 运行环境 | 当前结果 | `76b410c` 结果 | 归类结论 | 原因与处理方式 |
|---|---|---:|---:|---|---|
| `tests/perception/`（含新增 `test_real_io_replay.py`） | 基础 Python | **10/10 OK** | —（新整理/新增） | **已通过** | 含实机只读接入、合成 `nuc_static_v1` 与 8 类损坏反例 |
| `tests/grasping/` | 基础 Python | **10/10 OK** | — | **已通过** | 含离线真值隔离、四阶段评估、YCB 与 v2 复合几何 |
| `tests/scenes/` | 基础 Python | **14/14 OK** | — | **已通过** | 含 22 场景预设、两大正式主入口与基准任务等价回归 |
| `tests/integration/`（含新增 `test_equivalence_checker_counterexamples.py`） | 基础 Python | **14/14 OK** | —（新增） | **已通过** | 含 12 类目录、配置切换、严格报错与 17 类抓姿反例 |
| `tests/foundation/`（`test_contact_safety` / `test_launch_device` / `test_sim_runtime_commands` + 新增 `test_scene_roles_and_config_extensions`） | 基础 Python | **41/41 OK** | 39/39 OK（原有 3 项） | **已通过** | 新增补测覆盖全部 22 预设+2 别名角色与 `extra_data_types` 唯一差异 |
| `tests/legacy/`（`test_experiment1_scene` / `test_active_view_rgbd`） | 基础 Python | **9/9 OK** | 9/9 OK | **已通过** | 历史 M0/M1 场景与 RGB-D 测试保持通过 |
| `mobile_manipulator.real_io.check_offline` | ROS 2 Humble（仅合成消息） | **3/3 OK** | —（Codex 新增） | **已通过** | 无 ROS 初始化/DDS/设备访问 |
| `tests/foundation/test_parallel_gripper.ParallelConfigurationTests` | `env_curobo`（需 `torch`） | **4/4 OK** | 4/4 OK（基础环境 2/4 缺 torch） | **已通过（独立环境）** | 基础 Python 缺 `torch` 导致 1 项不可测；在 `env_curobo` 全过 |
| `tests/foundation/test_contact_policy.py` | 基础 Python | 17/18 OK（1 项 16 子用例 ERROR） | **17/18 OK（完全相同 16 子用例 ERROR）** | **历史既有失败（0 新回归）** | 原 M0 测试对所有 `SCENE_NAMES` 假设存在 `cfg.occluder`，对 M2A/M2C/Exp04 新增的 16 个多物体/货架预设报 `AttributeError`。未删旧断言、未改生产代码，已由 `test_scene_roles_and_config_extensions.py` 按场景类型全覆盖补测 |
| `tests/foundation/test_dynamic_occluder.py` | `env_curobo`（需 `torch`） | 4/5 OK（1 项 ERROR） | **4/5 OK（完全相同 1 项 ERROR）** | **历史既有失败（0 新回归）** | 与 `test_contact_policy` 同源：`test_presets_keep_layout_and_object_roles` 对 `MultiObjectTableSceneCfg` 访问 `cfg.occluder`。未删旧断言 |
| `tests/foundation/test_configuration.py` | 基础 Python | 9/10 OK（1 项 FAIL） | **9/10 OK（完全相同 1 项 FAIL）** | **历史既有失败（0 新回归）** | 仅 `WristCameraConfig` 在 M2B/M2C 新增字段 `extra_data_types: tuple[str, ...] = ()` 致 11 个键与旧快照 `configuration_before_yaml.json` 不同。未改旧快照，已由独立补测证明剔除该字段后其余全部 9 模块配置与历史快照 100% 一致 |
| `tests/foundation/test_parallel_gripper.ParallelUsdTests` & `tests/foundation/test_wheel_visuals.py` | 需 Isaac Sim (`pxr`) | 未测（缺 `pxr`） | 未测（缺 `pxr`） | **未测（待后续 Isaac 复验）** | 本轮严格禁止启动 Isaac Sim / 导入 USD 运行时 |
| `tests/` 根目录 Beta1/2/3 冻结物理验收脚本 | 需 Isaac Sim | 未测 | 未测 | **未测（待后续 Isaac 复验）** | 原位保留，零改动 |

**汇总**：基础 Python 日常离线单测 **98/98 OK**（较首轮 `87/87` 新增 11 项补测与反例测试），`env_curobo` 补充基础单测 **4/4**，`real_io.check_offline` **3/3**，历史既有失败全部在 `76b410c` 同现，**新回归 = 0**。

### 3.2 抓姿生成严格数值等价判据与 17 类合成反例验证

针对首轮 `verify_modular_equivalence.py` 对 GraspGen-X 仅断言 `same_count`、Edge/VGN 未断言方向/夹宽/分数/可选字段存在性、且 Python `max(0.0, nan)` 会静默吞掉 `NaN` 的问题，新建 [equivalence_checks.py](../../../launch/experiments/exp11_module_check/equivalence_checks.py) 并同步升级 `verify_modular_equivalence.py`。

**容差配置与物理/浮点依据**：

| 容差档位 | 适用方法 | 位置 `pos_mm` | 双轴 `approach/closing_deg` | 夹宽 / 可选距离 `mm` | 评分 `score_abs` | 结构硬检（全部强制） | 依据说明 |
|---|---|---:|---:|---:|---:|---|---|
| `cpu_deterministic` | 解析法 A/C/C-pos、VGN CPU | `1e-4` | `1e-4` | `1e-4` | `1e-6` | 数量、ID、顺序、全有限值、非零模向量、5 项可选字段存在对称、4 项元信息一致 | CPU 确定性算术理论应比特级一致，仅吸收 JSON 文本序列化末位舍入 |
| `gpu_fp32_network` | EdgeGraspNet-std / VN-Edge | `0.05` | `0.01` | `0.05` | `1e-4` | 同上 | 吸收单次 CUDA FP32 归约约 `1e-6` 舍入，同时远严于任何坐标/轴向/约定错位 |
| `gpu_fp32_diffusion` | GraspGen-X Diff / MoE | `0.10` | `0.05` | `0.10` | `1e-3` | 同上 | 多步去噪 CUDA FP32 存在 `1e-4 mm / 1e-3 deg / 1e-5 score` 浮点微差；`0.10 mm / 0.05°` 远严于 1 mm 物理尺度并强制保持 100% 顺序与零 `NaN/Inf` |

**验证结果**：
1. **17 类等数量合成反例（基于真实 Stage 0 GraspGen-X 64 条 / Edge 50 条 / VGN 1 条基准）**：`17/17` 精准拦截，覆盖位置偏移 `0.5 mm` / `0.01 mm`、相邻换序、改 ID、接近轴旋转 `0.5°`、闭合轴旋转 `0.5°` / `0.2°`、夹宽偏移 `0.5 mm`、评分偏移 `0.01`、可选字段 `grasp_depth_m` 缺失或 `pregrasp_opening_m`/`tcp_offset_z_m` 多出、坐标 `NaN`、分数 `Inf`、零模向量 `[0,0,0]` 以及 `gripper_convention` 篡改；
2. **本轮新严格比较器实跑验证**：
   - CPU 解析法（`centered_analytical` 24 条、`offcenter_analytical` 38 条、`offcenter_pos_only` 38 条）：全字段 `all_finite=True`、`optional_presence_exact=True`、`meta_fields_exact=True`，所有数值差 **`0.0`**；
   - `vgn_pretrained`（`env_curobo` CPU 实跑）：全字段 `all_finite=True`、`optional_presence_exact=True`、`meta_fields_exact=True`，所有数值差 **`0.0`**；
3. **首轮保存的 EdgeGrasp / GraspGen-X 记录核查（未复跑四环境全套）**：
   - 首轮 `edgegrasp_equivalence_report.json`（50 条：`0.0 mm / 1e-6° / 0.0 width / 0.0 score`，ID/顺序全等）与 `graspgenx_equivalence_report.json`（64 条：`0.000133 mm / 0.000095° / 0.000681° / 0.000112 mm / 3.31e-6 score`，ID/顺序全等）已记录的数值项全部落在上述严格容差以内；
   - **明确边界**：首轮落盘 JSON 未保存后置 `edgegrasp`/`graspgenx` 的逐条候选明细，因此 `all_finite`、`optional_presence_exact` 与 `max_grasp_depth_diff_mm` 是在代码层面补齐并通过 17 类反例与 CPU/VGN 实跑验证，尚未在 `env_edgegrasp` / `env_graspgenx` 中重跑全量推理（遵循本轮不复跑四环境全套原则；后续任一次运行 `verify_modular_equivalence.py` 将自动强制执行）。

### 3.3 cuRobo 规划器 3 例全字段配对核查与证据范围边界

本轮在 `env_curobo`（RTX 2060，串行）对 cuRobo 3 个固定用例开展小样本配对验证，补全了首轮未比对的 `segment_endpoints`、`segment_lengths`、`curobo_stage_status`、`min_joint_margin_deg`、`used_home_unfold` 与全部 4 阶段独立 15 轴 OBB 审计（详见 [round2_curobo_small_report.json](../../../generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify/round2_curobo_small_report.json)）：

| 用例 | 离散结局 & `curobo_stage_status` | 分段数与长度 `segment_lengths` | 端点最大关节差 `segment_endpoints` | TCP 误差差值 & 关节裕度差 | 4 阶段独立 OBB 审计（`samples_checked` / `closest_pair` / 净空差） |
|---|---|---|---|---|---|
| `C02_pos_offcenter` (`PASS`) | 9 项离散 + 5 阶段状态 **100% 全等** | 6 段长度 `15/77/39/20/58/39` **0 差** | **`0.0 rad`**（全部 6 段） | `0.0 mm` / `0.0°` / `0.0°` | 4/4 全等（`136/23/1/81` 样本、最近对全等、外/自净空差 **`0.0 mm`**） |
| `C10_rej_offcenter` (`L4_approach`) | 9 项离散 + 2 阶段状态 **100% 全等** | 2 段长度 `15/77` **0 差** | **`8e-7 rad`**（`unfold=0.0`） | `0.0 mm` / `0.0°` / `0.0°` | 4/4 均为 `None`（一致） |
| `C08_net_edgegrasp_std` (`PASS`, `flip=True`) | 9 项离散 + 5 阶段状态 **100% 全等** | 6 段长度 `15/58/39/20/39/39` **0 差** | **`6e-7 rad`**（各段 `0.0–6e-7`） | `1.1e-5 mm` / `3e-6°` / `0.0°` | 4/4 全等（`59/14/1/80` 样本、最近对全等、外净空最大差 **`0.000505 mm`**、自净空最大差 **`0.000013 mm`**） |

**cuRobo 等价性证据范围明确区分**：
- **已验证（Verified）**：9 项离散结局与失败阶段、各段 `curobo_stage_status`、每段终态 6 轴关节构型 `segment_endpoints`、每段步数 `segment_lengths`、`tcp_pos/rot_err`、`min_joint_margin_deg` 以及 4 阶段独立 15 轴 OBB 审计（`valid`/`reason`/`stage`/`closest_external_pair`/`closest_self_pair`/`samples_checked`/`min_external_clearance_m`/`min_self_clearance_m`）。
- **未保存（Not Saved in Stage 0）**：Stage 0 基准未保存每段从起点到终点的中间逐点稠密关节序列（仅保存了端点、步数及覆盖全轨迹抽样的 OBB 审计结果），因此**不宣称中间稠密路点逐点等价**。
- **未测（Untested / Deferred）**：Isaac Sim 实景建场、USD 碰撞体组合加载与 120 Hz PhysX 连续物理轨迹复验（留待评审通过后进入下一阶段单幕冒烟）。

---

## 四、下一阶段实机早期验证准备清单（不涉及运动执行）

承接 [实机早期验证方案](../../20261222_real_hardware_plan.md)，在下次进入现场只读测试前按序核对：
1. **NUC 现场核验**：核对实车 NUC 上 `CarNav` 实际 Git 版本与本机只读参考 `92aeb7b60e8b8f65732697c9c4ee2a66d3eaa2ab` 是否一致；确认 `/camera/camera/{color,aligned_depth_to_color}/{image_raw,camera_info}` 畸变参数 `D=0` 与深度 `16UC1` 毫米单位；独立解压 `generated/real_io/20261222_readonly/real_io_nuc.tar.gz` 先跑 `python3 -m real_io.check_offline -v`。
2. **第一轮静止相机重复性采集**：在开放桌面放置实测尺寸规则盒体与标定板，运行 `python3 -m real_io.capture captures/camera_01 --frames 10`（3 组），传回服务器用 `python3 -B -m mobile_manipulator.perception.real_replay <dir> --out-dir <out>` 核查平面残差、尺寸偏差、边缘空洞与夹指入镜边界。
3. **机械臂只读停稳反馈核验**：确认机械臂静止且 `arm_allow_motion:=false`，运行 `python3 -m real_io.capture captures/pose_01 --frames 10 --with-arm`；在服务器用相同基座与末端定义对比 `UrdfArmChain` FK 与控制器位姿读回。
4. **腕部相机跨视角手眼复核**：人工安全切换 3–5 个停稳视角拍摄同一固定标定板，在统一末端参考系下校验 `T_armbase_marker(i)` 跨视角一致性，待误差达标后再为服务器端解锁世界/基座系多视角融合与纯预测可视化。
