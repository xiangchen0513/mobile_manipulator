# infra01 独立复核与配置、场景维护方案

2026-12-25 · 独立工程评审 · 当前工作区 · 供导师接手开发前核对

**建议保留四层分工，修正配置解析与两类场景入口后再定基线。** 现在可以用作离线研究工程。还存在会改变比较条件、放过无效反馈或误记成功的问题。未批准在线执行。本文是现状和建议，具体改造见 [infra02 任务书](../../handoffs/2026-12/20261225_1836_gemini_infra02_config_scene.md)，研究判断见[阶段综述](../../handoffs/2026-12/20261225_1655_research_stage_summary.md)。

## 1. 复核了什么

对照 [infra01 原报告](20261225_1530_infra01_maintainability_refactor.md)。封存清单 228 项通过，工作区与交付清单 83 项匹配。基础配置、模块切换、逻辑修复等 44 测试通过，另加场景 4 项及隔离环境补跑动态遮挡 5 项，共 53 项。另在 Python 优化模式复跑其中 19 项。动态遮挡测试用本机 env_curobo 并隐藏 GPU。没有重启仿真、调用网络权重推理或控制设备。测试通过只覆盖相应输入。未给每条旧逻辑做等价性证明。

已有进展值得保留。候选库条件、阶段化失败原因、未核验标记、固定底盘外碰分离、来源对账与评测均有针对性修正。严格执行入口与历史执行器并存，不能从新函数测试推断所有调用点已切换。下文区分实测反例和设计建议。

## 2. 配置是否合理

[统一入口](../../../mobile_manipulator/config/infrastructure.yaml)适合日常选型。把所有参数塞回一个大文件会使不同后端、实验条件和机器人参数互相干扰。建议导师只需要理解“选方法、选场景、选任务、看最终配置”四件事。

| 当前位置 | 应当负责 | 判断及建议 |
|---|---|---|
| `config/values/*.yaml` 与对应 Python 配置 | 机器人、相机、夹爪、控制、仿真默认事实，单位及合法范围 | 保留六份 YAML。Python 负责类型、派生与约束。禁止用算法预设覆盖硬件限位。传感器裁剪范围与任务可信深度分列 |
| `config/infrastructure.yaml` | 六类方法的日常选择 | 保留。未传 profile 时唯一默认入口。明确旧实验中哪些入口实际读取它。注册表里可查到的方法未必可直接构造 |
| `config/algorithms/*.yaml` | 分割、地图、生成、可达性、独立 IK、抓取规划的分方法默认值 | 保留。不同方法参数隔离。把世界坐标下的任务区从后端默认中抽离。记录最终采样种子及候选预算的来源 |
| `config/profiles/*.yaml` | 命名的一组覆盖 | CPU、受控真值、GPU 研究三种用途有价值。建议固定基准采用明确锁定的完整选择，日常调参用主入口。给出与主入口差异，避免维护两份无提示的默认值 |
| 场景、任务、实验 | 场景给结构及工作区，任务给实例、目标和初态，实验给预算、种子、方法覆盖和输出 | 建议新场景目录先保持类型化工厂。需要用户手改尺寸时再由 YAML 提供唯一的数值来源。场景和算法用一份最终记录关联 |

**默认数值的适用范围。** 当前解析为 YOLOE broad、nvblox、EdgeGrasp 标准版（42，200）、ComfortRM4D、独立 DLS、cuRobo（舒适限位、2 mm 球缓冲、禁用 CUDA Graph）。这组选择与近期 C06 研究分支相近。宽类匹配要记录 `cup→mug`，不能报作严格细分类。GPU 研究组合需要分环境运行。独立 IK 不替换 cuRobo 内部求解器。选 B2 建图也不使完整抓取优化器自动消费 ESDF。CPU 预设禁用分割、地图和可达图，适合拿点云或合成几何做调试。受控真值配置仅限有标记的对照。

两种地图都默认世界中心 (1.05, 0, 0.72) m、范围 (0.80, 0.80, 0.60) m。对应 x 约 0.65–1.45、y ±0.40、z 0.42–1.02 m。当前货架内宽 0.96 m，大于图宽 0.80 m，图不能保证包含全货架，更不覆盖全臂。将来移动工作区应由场景和布局明确给出坐标系、中心和范围，后端只选择分辨率、截断等。传感器裁剪 0.02–10 m、分割有效深度 0.05–3 m、部分回放用 2.20 m 上限、建图默认 2.50 m，各有不同职责。导出每条链实际生效的深度掩膜规则及被剔除数量。不要把所有上限机械地设为同一值。

### 复现的配置问题

主要入口为 [infrastructure.py](../../../mobile_manipulator/modules/infrastructure.py)。加载、派生和健康检查之间还没有共享完整的解析结果。

| 优先级 | 操作与观测 | 影响及验收要求 |
|---|---|---|
| 高 | 显式传入不存在的 `algorithms_dir`，B2 仍被选中，参数变为空字典 | 静默使用构造器默认值可能改变地图范围。显式错误路径和所需分文件缺失必须报错。旧单文件仅在明确识别时兼容 |
| 高 | YOLOE 设 strict，用 `with_overrides` 切到 YOLO26 再切回，得到 broad | 同一对象派生的消融变了匹配规则。保留按方法分组的完整来源，A→B→A 应与直接解析 A 一致，B 不继承 A 的参数 |
| 高 | 临时空项目根下 `doctor` 报 RM4D 文件缺失，`create('reachability')` 却成功构造 ComfortRM4D | 检查路径和实际构造路径分离。只解析一次绝对路径，检查和实例共用，记录实际加载文件身份。找不到时不能偷用另一工程根 |
| 中 | 未选中方法的 `yolo26_coco_seg.imgsz_typo` 未被拒绝，健康检查仍显示配置有效 | 所有传入参数都检查归属、名称和类型。合法的非当前参数可以暂存，但须标为未生效 |
| 中 | 主配置中建图下限 3 m、末层上限 4 m，被中间默认 2.50 m 拒绝。对调覆盖顺序可通过 | 将逐层字段检查与合并后的跨字段检查分开。这里只验证合并逻辑，不推荐用 3–4 m 抓取 |
| 中 | profile 中三个布尔元数据写成字符串 `"false"`，全解析成 True | 元数据已失真。未观察到由此直接获得执行许可。布尔值严格按类型校验，申明、实际依赖、是否用真值、运行许可分别记录 |
| 易误用 | 主配置改 YOLO26，再指定 `gpu_research`，最终仍为 YOLOE | 与当前覆盖优先级一致。打印覆盖差异即可，不能暗改既有实验优先级。检查工具要区分可导入、权重存在、设备可用和后端实测 |

**建议统一解析。** 按算法默认、主文件、命名组合、实验、调用方依次处理。用同一个解析函数服务 load、with_overrides、CLI、doctor、create。输出方法 ID、参数值与来源、被覆盖项、根目录、资源实际路径、依赖环境、场景与工作区、是否用真值、缺少的能力。入口打印摘要，运行时保存机器可读快照。构造器消费快照。当前无需引入新的配置框架。

## 3. 两类场景与历史依赖

用户已将研究对象限定在 **50 cm 开放桌面** 和 **操作层高 50 cm 的受限货架**。主货架净空 35 cm，30 cm 属参数变化。高度、物体包、布局和目标类别不再各占一个场景入口。保留受控评测和历史证据，退出日常使用的 M0 演示无需继续作为公共 API。

| 现状 | 证据与处理 |
|---|---|
| 公共列表仍面向历史实验 | [场景表](../../../mobile_manipulator/scene/scene_cfg.py)列 22 个 ID，2 正式、5 变体、14 历史、1 空场。`get_scene_cfg` 接受 `open_table_50` 和 `constrained_shelf_35`，两者却均不在 [GUI](../../../launch/mobile_manipulator_gui.py) 的 `choices=SCENE_NAMES` 里。GUI 可在参数解析时拒绝正式名称。改为两种规范名称，空场仅留调试，旧 ID 单独解析供历史回放 |
| 有效配置没有改变障碍 | [工厂](../../../mobile_manipulator/scene/formal_scenes.py)设 `include_ceiling=False`，与 True 的 [结构](../../../mobile_manipulator/scene/unified_shelf_scene.py) 和 [规划用盒](../../../mobile_manipulator/scene/usd_collision_validator.py)均保留 Ceiling，37 个盒完全一样。三层结构的顶板还承托上一层。建议三层结构明确拒绝该组合，需要无顶板时使用开放桌面或另行定义受支持结构 |
| 输入错误进入几何 | 净空 −0.05 m、深度 −1 m、未知默认目标名均可构造，字符串 `"false"` 仍开启侧壁。未知 `rack_style` 落入旧单层结构生成 12 盒。要求进入几何前拒绝，禁止用历史结构兜底 |
| 同一类语义出现不同名字 | 桌面沿用 `shelf_inner_width_m` 等货架术语，`UnifiedShelfScene` 同时生成桌面与货架，`EXP03C_DEFAULT_OBJECTS` 保存仍在使用的内置物体。改为中性工作区几何、独立内置资产目录和两族专有参数。仅在历史读取层翻译旧字段 |

### 依赖清点与退役处理

静态扫描了公共包、launch、tools 和 tests 的 Python 绝对导入。表内为直接导入文件数，不包含命令行字符串、动态导入、文档和间接调用。完整名单在下方证据目录。

| 当前文件或入口 | 直接引用 | 建议 |
|---|---:|---|
| `tasks/ground_truth_grasp_rgbd.py` | 4 | GUI 与三项诊断仍引用。撤掉 M0 公开选项、演示命令与顶层转发。要回看时读旧记录 |
| `tasks/ground_truth_grasp.py` | 11 | GUI、8 个工具及两个旧任务仍使用。提取必要的公共功能或迁移测试，退役演示主流程。避免用模糊的“自主抓取”给真值脚本改名 |
| `tasks/occlusion_scene.py` | 6 | 把仍有测试的遮挡几何判别迁入场景几何或测试夹具，移除固定 40 cm 遮挡演示 |
| `tasks/visual_grasp.py` | 1 | [主动观察环境](../../../mobile_manipulator/envs/active_view_env.py)正导入 `evaluate_geometry_commit`、`execute_full_physics_commit`。先分离训练代理与物理评测，再退役旧转发 |
| `scene/tabletop_scene.py`、`scene/multi_object_scene.py` | 3、9 | [运行时](../../../mobile_manipulator/sim/runtime.py)仍有无条件导入与类型分派，exp03 也直接引用后者。先解除正式路径对旧类的依赖，再处理旧兼容路径 |
| `launch/missions/01–03` 及 GUI 旧参数 | 间接路径 | 整组退出默认界面与快速开始。诊断中仍有价值的相机、安全、夹爪检查独立保留。不能通过修改高度把旧场景冒充新基准 |

公共包中还发现 32 个 `sys.modules[__name__]` 转发标记，分布在 perception 23、tasks 4、planning 3、scene 2。转发数量不等于废弃功能数量。先去掉本次确定不再支持的演示入口。其余按调用点迁到规范路径。`tasks/` 顶层四份随机布局 JSON 是指向 `tasks/data/` 的符号链接，清理前确认读取方，避免误删真实数据。

### 建议目录与命名

`scene/catalog.py` 只注册两族，`scene/open_table/`、`scene/constrained_shelf/` 各放配置和几何。`scene/shared/` 放公共结构描述、物体放置与场景构建。碰撞、接触和运行保护保持独立。`tasks/scenarios/` 管固定任务和随机布局，`tasks/data/` 管布局数据。场景几何输出同一份结构描述，渲染、物理与规划共享。注册表派生 UI 选项、文档和解析规则。旧 ID 和旧实现按实际依赖隔离，正式路径不导入旧演示。

| 概念 | 建议名或处理 |
|---|---|
| 研究场景族与预设 | 族名 `open_table`、`constrained_shelf`，默认预设沿用 `open_table_50`、`constrained_shelf_35`。后者 35 指净空，操作层高度另列。`exp04_*` 仅作历史来源 |
| 公共几何与资产 | `WorkcellGeometry`、`support_height_m`、`width_m`、`depth_m`、`front_edge_x_m`、`BUILTIN_OBJECT_SPECS`。货架专用 `clearance_m`、侧壁、背板和层板只在货架定义 |
| 固定和随机任务 | `rack_dev_scenarios.py`、`shelf_scenarios.py`、`randomized_shelf_scenarios.py` 按职责归入 `tasks/scenarios/`。布局清单保留数据版本、样本编号和历史关联 |
| 真值用途 | 旧真值演示退役。受控分割保留 `oracle_controlled`，评测真值保留 `posthoc_ground_truth` 等明确来源标记。在线预测、受控上界、事后评估不共用模糊的 `target_pose` |
| 长期在用的文件 | `mobile_baselines.py` 和 `decision_catalog.py` 按实际策略与调度职责命名。`legacy_m2b_eval.py` 只作为旧指标复算。保留历史文件内原实验名，无需强行抹除出处 |

## 4. 另两类会影响可靠性的反例

- [严格执行函数](../../../mobile_manipulator/tasks/strict_grasp_executor.py)中，模拟回执为 succeeded 且 actual_at_target 为真，但反馈六关节全 NaN，实际返回 `(True, 'ok', nan)`。比较 NaN 与容差不能发现异常。目标、初读、每拍反馈和判稳期均需检查形状与有限性。中止后不得再进入下一段，不能取消外部接管者的命令。该反例使用 CPU 替身。
- [严格评测](../../../mobile_manipulator/evaluation/strict_episode_eval.py)中，布尔 False 会拒绝，字符串 `"false"` 作为类别证据或流程完成却仍可报按类成功。申明邻物后去掉其全部状态，或删去抽出中间一拍，正例仍可通过。保持段连续性不能替代抽出段完整性。要求必需证据缺失时报告缺证，分别保留机械保持、身份关联、类别、邻物与工作流结果。

## 5. 复核入口

本机[独立留档](../../../generated/maintenance/infra01_maintainability_refactor/20261225_165314_codex_review/)含 `review.py`、`references.py`、普通及优化模式输出和清单。临时目录名归一后两次探针结果一致。本地生成物不保证随源码分发。以下命令在仓库根运行，不写历史目录。

```bash
D=generated/maintenance/infra01_maintainability_refactor/20261225_165314_codex_review
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 python3 -B "$D/review.py"
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B "$D/references.py"
(cd "$D" && sha256sum --quiet -c manifest.sha256)
```
