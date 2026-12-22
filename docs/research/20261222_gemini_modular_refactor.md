# Gemini 任务书 · 按能力整理可选模块并验证切换

2026-12-22 · 先读[最新交接](20261222_gemini_handoff.md)。这是一次小范围工程整理，完成后交评审，不启动第八批科学实验。

**目标**　研究者能在代码目录中找到每一类方法，用一条命令列出选项和使用条件，改一项配置完成一次有意义的替换，并从输出核对实际调用。以后接入新抓姿生成器或 IK 时，只需在对应类别增加适配和登记，已有实验仍可沿用原入口。

## 1. 先盘点并保留对照

- 在当前工作区核对文件和调用链，列出准备新增、修改的少量文件。先用旧入口在新产物目录保存小样本基准，记录输入身份、命令、环境、种子和结果。保持历史工作区，勿用 Git 切换或重置来制作对照。发出简短计划后直接执行。
- 按下表核实真实代码和现有运行环境，补齐遗漏。全部大类都要有可查入口，区分可配置运行、仅能独立调用、只读回放、历史实验、预留接口。是否已在当前环境验证另列。单一实现照实列出，避免凑成多选。

| 能力 | 优先核实的已有实现与归属 | 本轮边界 |
|---|---|---|
| 场景、传感与输入 | `scene/`、`sensors/`、`perception/observation_replay.py` | 分清仿真采集、观测回放、事后真值 |
| 分割与感知 | `perception/segmenter.py` 的 BaseSegmenter、Oracle、Degraded、Semantic、Instance | 标注受控输入、权重、需要外部 predict_fn 的插槽。预存掩膜走回放 |
| 局部建图与融合 | `multiview_fusion.py`、`unified_local_env.py`、VGN 的 TSDF | 区分融合器和同一地图的点云、占据、TSDF 输出，保留未知空间 |
| 抓姿生成 | `grasp_interface.py`、`offcenter_grasp_generator.py`、`vgn_grasp_generator.py`、`edgegrasp_adapter.py`、`graspgenx_adapter.py` | 解析 A/B/C、VGN、Edge std/VN、GraspGen-X 分项。明确真实推理、候选缓存、预训练依赖 |
| 抓姿适配、评价与选择 | GripperFrameAdapter、`grasp_candidate_store.py`、`grasp_diagnostics.py`、`compound_geom_eval.py`、历史选择脚本 | 候选本体与站位评价分开。C→std 为共享预算选择策略，K 是预算，离线真值评价单列 |
| 可达性和前筛 | `kinematics/rm4d.py`、`launch/experiments/exp10_batch7/filter7.py` | 分开列地图先验、给定站位的臂展约束、世界系工具与静态结构干涉。第七批先留实验入口，保留原容差和适用假设 |
| 正逆运动学 | `control/arm_kinematics.py` 的 UrdfArmChain、`tasks/grasp_executor_6dof.py` 的 FastConstrainedIK、`planning/curobo_batch_ik.py` 的 Query / BatchIK | 区分 FK、单目标 IK、批量 IK 和原 q 核验，声明空夹爪、多解和环境限制 |
| 碰撞与独立复核 | `scene/collision_geometry.py`、UsdCollisionValidator、`planning/curobo_xarm6_model.py` | 后端球模型与独立 OBB 复核分别记录，保留既有放行规则 |
| 完整抓取规划 | GraspPlanner6D.plan、CuRoboGraspPlanner.plan_grasp | 区分后端内置 IK 和外部独立 IK。明确预抓、进近、持物模型、抬升与抽出支持 |
| 执行和控制 | `tasks/grasp_executor_6dof.py`、`control/`、`sim/` | 列出冻结入口及输入输出。第七批前馈反例只留报告索引 |
| 高层决策和训练 | `tasks/active_view/`、`tasks/mobile_baselines.py`、`tasks/mobile_active_actions.py`、`envs/` | 标出历史基线、已实现动作与待研究方向，保持环境分离 |
| 评测与可视化 | `viz/`、各批离线评估及可视化入口 | 与在线路径分开，禁止用事后标签参与排序或回退 |

## 2. 做小范围代码整理

1. **按类放代码。** 在现有功能包里增加容易发现的分组入口或薄适配文件。例如 `perception/segmentation.py`、`perception/grasp_generators.py`、`kinematics/ik.py`、`planning/grasp_planners.py`，具体名字结合源码决定。已有清晰入口优先复用。给交叉职责的旧大文件提供按类访问的入口，暂不大拆或搬迁。保留原模块路径、类名、参数、方法 ID、默认值和旧脚本。公共包不得反向导入 `launch`，实验独有实现只索引路径。
2. **一个地方查可用选项。** 每类维护自己的轻量定义，统一列表汇总，支持按类查询及查看详情。至少能看到稳定 ID、中文说明、实现路径、输入输出、依赖环境和权重、限制、验证状态与示例。列表命令可在无 Isaac、无 CUDA 和无网络权重的基础环境运行，按需加载重依赖。避免一个巨型注册文件、扫描导入所有实现或复制算法。文档选项表从同一份定义生成或核对。
3. **配置实际驱动调用。** 沿用已有配置习惯，提供短配置或命令行覆盖示例，分别演示只换抓姿、只换独立 IK 和只换整套规划。输出解析后的配置、实际后端及来源。非法 ID、缺依赖、缺权重、能力不兼容或参数未生效时指明原因，禁止静默替换、跳过审计或用缓存冒充推理。可在独立环境用同一份输入分进程验证。
4. **复用既有约定。** 抓姿沿用 `GraspGeneratorProtocol.generate`、`GraspObservationInput`、`GraspCandidateProposal` 及 `make_grasp_generator`。保留相机、世界、底盘、法兰和 TCP 语义，核对旋转约定、长度单位、开口与偏置。独立 IK 输入明确世界系法兰目标、底盘 x/y/yaw、场景、开口及种子。保留原 q、翻转与各解来源，避免展平后丢支。原有结果类型可用薄包装透传。
5. **有边界地组合。** 优先打通观测回放 → 解析抓姿 → 固定站位既有规划与独立审计。独立 IK 可走同一候选导出的端点对照入口。若规划器内部固定使用自身求解器，明确展示该绑定，拒绝无效覆盖。保留原排序、预算、早停、失败阶段与未检状态。不得将当前底盘的失败写成抓姿永久无效。

## 3. 离线验收与停止条件

| 检查 | 最小可核查结果 |
|---|---|
| 入口与分割 | 基础环境列出所有大类并能查单项。用小样本走已有受控分割入口，条件允许时比较 Oracle 和固定种子的 Degraded。没有相应原始输入时明确标记，单独验证回放掩膜读取 |
| 抓姿 | 用同一份 C02 双视观测实际切换 `centered_analytical` 和 `offcenter_analytical`。各自与旧入口配对，核对生成数、候选 ID、顺序、位姿和开口。保留 `offcenter_pos_only`。至少另查一个已有网络候选的来源和接口 |
| IK 与规划 | 固定同一组端点比较新旧自研调用，再用现有独立环境验证 cuRobo 调用。整链选至少一个已知规划正例和一个历史拒绝例，如 C02、C10 的具体候选。比较每个后端自己的新旧结果，核对翻转、首解、调用数、失败阶段和独立审计。记录实际运行的 ID 和条件，不要求不同算法得出同解 |
| 隔离与异常 | 在线入口隔离离线真值后仍可运行。核查错误 ID、缺可选依赖和不支持组合。确认旧导入和典型旧调用仍可用，新增公共包无实验脚本依赖 |
| 复核 | 在对照前固定容差，离散字段逐项核对，连续量报告最大差。若有随机性，记录种子和重复波动。发现等价性破坏先修复此次改动。缺设备或环境时保留未测原因和复现命令，继续其余离线工作 |

不另装全套环境，不重跑历史大批次，不改算法、默认策略、冻结物理、控制、第三方源码或历史归档，不启动 Isaac，不涉及站位求解、RM4D 改造或训练。旧文件若有历史哈希依赖，优先新增薄入口，禁止改写校验清单来掩盖变化。遵守 [AGENTS.md](../../AGENTS.md) 和交接中的 Git 边界。

## 4. 交付

- 在 `docs/research/` 提供一份中文模块使用指南，包含目录树、选项查询、三种切换的可复制命令和新增一种实现需改哪些文件。明确真正可切换、仅索引及未验证的项目。
- 小样本入口、`COMMAND.md`、独立新产物和中文记录沿用仓库实验目录约定，可用 `exp11_module_check`。记录所用数据路径、版本、运行环境和配对差异，同步总账及涉及的研究问题。
- 最后给出改动文件、实际运行结果、未完成项和边界，便于评审窗口复核。完成即停，保留工作区，不提交或推送。
