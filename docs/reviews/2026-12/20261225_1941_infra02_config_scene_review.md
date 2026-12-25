# infra02 独立复核与基线前收尾范围

2026-12-25 · 工程复核 · 工作区基于 `83491f9` · 离线 · Q12

**接受两类场景目录和分层配置的设计，建议暂停结构性重构。** 保留两项基线前必须修正的问题，即地图配置会静默被覆盖、错误布局可能直接进入场景写入。另有正式入口、事后评分与旧诊断需要对齐。下文第 5 节可直接作为 Gemini 的收尾任务。未启动 Isaac、GPU 推理、真实控制或新研究实验。

[执行方报告](20261225_1922_infra02_config_scene.md) · [原任务书](../../handoffs/2026-12/20261225_1836_gemini_infra02_config_scene.md) · [上轮反例](20261225_1655_infra01_config_scene_audit.md) · [研究综述](../../handoffs/2026-12/20261225_1655_research_stage_summary.md)

## 1. 证据与已接受范围

- 在维护归档中校验 56/56 项。按 `source_inventory_after.json` 逐文件对照 226 个公共 Python 文件，哈希全匹配，无额外 Python 文件，均能解析。`changed_files_manifest.json` 仅列原始 Git 状态及保护路径等字段，不能据此证明工作区每个测试与文档均与交付时一致。
- 普通和优化模式各跑同一组 61 项，均通过。补跑上轮因依赖未完整运行的三份测试，动态遮挡 5/5、车轮 3/3、平行夹爪 8/8 均通过。两组共 77 个不同的定向测试。另跑旧场景测试 4/5，仍有一项真实失败。执行方统计的“0 非预期失败”采用单独归类，不能写成全仓测试全绿。
- 复现 YOLOE strict → YOLO26 → YOLOE，返回 strict。缺算法目录、未选方法参数拼写错误被拒。临时项目根的 RM4D 检查与实例化均找不到文件，未回退到当前仓库。`example_05` 可在 CPU 运行。上一轮模拟全 NaN 反馈已拒绝。类别与完成标志字符串、缺声明邻物、抽出中间缺拍也均被拒绝。
- [场景注册表](../../../mobile_manipulator/scene/catalog.py)与 [GUI 参数解析](../../../mobile_manipulator/sim/gui_cli.py)接受正式名称，empty 是默认调试空场。两类正式 mixed 工厂各有 20 个对象。原 22 个名称用兼容入口逐一可读，未逐个验收运行时。正式桌面 5 盒、货架 37 盒，按上轮同一序列化方法取得的静障摘要前缀分别为 `bb0f43827e66c332`、`39b03638bf8015a1`。平移 x +0.20、y −0.10 m，所有静态部件跟随。三层货架关顶板、负净空、字符串侧壁开关和不存在的目标名均被拒。
- 旧演示和任务顶层转发已经移除。仍需区分历史脚本回读与正式入口。没有理由再为本轮继续拆 perception、planning 或批量改类名。

## 2. 配置与场景绑定

同一方法下，是否显式传入场景会改变工作区。下表是两种后端的实际工厂参数。未加载 GPU 模型。

| 入口 | 世界中心 m | 范围 m |
|---|---|---|
| 不传场景，保留算法文件中的历史 C06 默认值 | (1.05, 0, 0.72) | (0.80, 0.80, 0.60) |
| `scene='open_table_50'` | (1.05, 0, 0.75) | (0.80, 1.20, 0.66) |
| `scene='constrained_shelf_35'` | (1.05, 0, 0.68) | (0.80, 1.20, 0.60) |

**对研究的影响。** 新场景扩大了横向覆盖，货架图中心还下降了 4 cm。与 exp18/21E 比较时应显式复用原工作区，或把新工作区列为对照变量。不能把改变地图边界获得的覆盖收益归给补观。当前 GUI 只负责建场，历史实验脚本也有自己的参数，改变总配置不会自动改写这些流程。

**C1　优先级冲突，已复现。** [指南](../../guides/infrastructure.md)规定算法默认、场景、主配置、profile、实验、调用方逐级覆盖。[解析器](../../../mobile_manipulator/modules/infrastructure.py)在主配置和 profile 之后才写场景值，`CONFIG_PRECEDENCE_ORDER` 还缺 scene_workspace。用临时 YAML 将主配置中心改为 (1.14, 0, 0.71)，profile 改为 (1.16, 0, 0.74)，不传场景时各自生效。传正式货架都变成 (1.05, 0, 0.68)。调用方先设中心再派生桌面配置也会丢值。直接将二者同时传入则保留该值。当前主文件 `params: {}` 不触发主配置覆盖反例。

**C2　场景切换与记录脱节，已复现。** `load(scene='open_table_50').with_overrides(scene='empty')` 仍将建图归为 open_table_50。传 `scene={}` 也能成功。货架配带 `scene_id='open_table_50'` 的工作区且中心 x=9 m 仍通过。显式局部区域有用途，问题在于不同场景身份没有核对。关闭货架侧壁，静态几何改变，`provenance()['scene']` 与 `resolved_config()` 却均和原来相同。不能靠这两项重建实际环境。`with_overrides` 及首次加载应共同从原始分层值解析，导出结构开关、资产来源与静态几何摘要。

**C3　默认构造与工厂语义不一致。** 直接实例化两个配置类，`asset_pack='mixed'` 却只有内置 8 个物体，默认目标 bottle。具名工厂的 mixed 有 20 个物体。直接构造货架可带错误的 `asset_pack` 或桌面 `scene_id`。传 `default_target_name=' bottle '` 在构造时按去空白名验证，读取 target_path 时却以原字符串报 KeyError。建议统一收敛到工厂，配置对象的元数据必须与实际对象一致。

## 3. 运行与评测边界

**S1　任务布局在写入前没有整体验证。** [WorkcellScene.reset](../../../mobile_manipulator/scene/shared/builder.py)逐个遍历已有对象，用名称查本次输入。用真实 reset 函数和内存替身接收写入，`object_poses={'can_typo': (1,0,0.51)}` 没有报错，实际 can 留在 (−2.50, 0.20, 0.056) m 停放处。错误可能让原定的遮挡或碰撞邻物消失。给 can 的 x 设 NaN 或四元数设为全零，数据都传至替身写入口。未在物理引擎尝试。合法缺省对象允许停放，显式指定但未知的对象必须拒绝。应在修改活动目标和任何物体前完成整批输入检查。

**E1　严格评测仍信任矛盾的成功摘要。** [事后评测器](../../../mobile_manipulator/evaluation/strict_episode_eval.py)在正例上单独加 `aborted=True`，或给出 `aborted_at_stage='5_shelf_extract', abort_reason='STOP'`，保持 `completed_all_stages=True`，均返回 `category_grasp_success=True`。另有仅留抽出末拍、保持 240 拍且无阶段清单的样例也通过。现有机制能验证提供的片段内部连续，不能证明片段完整。第 5 与第 7 段之间存在第 6 段，不能强行要求两段相邻。需用阶段清单或等价边界核对完整性。若仅作为片段诊断，允许汇报局部量测并标明全程缺证。这些都是合成反例，未据此认定历史物理结果错误。

## 4. 导师接手时的入口风险

- [根 README](../../../README.md)表格与示例使用 `exp04_table50_mixed`、`exp04_rack35_mixed`，实际 GUI 参数解析均退出 2。请使用 `--scene open_table_50` 和 `--scene constrained_shelf_35`。遵照约定未改根文件，交由长期文档负责人同步。当前 [COMMAND](../../../COMMAND.md) 已给新名称。
- `python3 -B -m mobile_manipulator.modules profile --scene tabletop40 --summary` 仍退出 0。模块 CLI 通过兼容解析器接受退役场景，GUI 则拒绝。保留旧脚本回读可行，公开 CLI 应限制到统一列表。
- 在 tools/diagnostics 中静态找到至少 8 个包含旧场景常量的参数列表，详见复核日志。尤其是 `check_wrist_camera.py`、`check_parallel_gripper.py` 仍把 tabletop40 传给新 GUI。前者还把任意有配置场景的报告写为 tabletop40。需要保留的诊断应适配当前场景，依赖旧几何的应明确退役。未执行这些仿真脚本。
- [旧测试](../../../tests/legacy/test_experiment1_scene.py)第 62 行仍要求实验场景公开展示，后续还硬编码在 GUI 主文件寻找 add_argument。现已抽到 gui_cli.py。应更新为“旧预设可回读、正式 GUI 不公开”，保留另外四项几何和不可变性检查。

## 5. 给 Gemini 的有限收尾任务

在原项目遵守 AGENTS.md、GEMINI.md 与文档规则。沿用 infra02 许可范围，纯 CPU、禁止仿真、GPU、实机、Git 写操作。保护四份长期文档、CarNav、实验冻结脚本、归档、资产和控制语义。先复现本报告的反例，只做以下修改，不继续大范围拆目录。

1. 优先修 C1、C2。按指南统一六层优先级，显式 mapping_workspace 高于自动推导并记录来源。校验场景身份和类型。直接和派生入口对同一组输入必须一致。切空场清除旧绑定，不得隐式沿用前一场景。验证两个后端、两类正式场景、空场与移位场景，覆盖 profile、主配置、实验和调用方同时有值的冲突情形。保持三组默认工作区数字。
2. 修 C3、S1。明确直接构造类的真实默认资产包，校验族名与目标名。两种正式场景均测合法布局、错名字、NaN、零四元数和最后一项非法。任何错误必须在首次写入之前拒绝，活动目标也不变化。保留显式未激活对象停放。
3. 修 E1。中止证据优先于成功摘要。完整评测要求可核对的抽出和保持边界，不把这种要求强加到单纯片段诊断。测试完整正例、两种矛盾中止、缺首尾、缺中间、重复阶段和合法外抬间隔。四项结果继续分列。
4. 对齐模块 CLI、GUI 与现行诊断说明。旧参数只在隔离回读可用。已退役诊断不再向正式 GUI 发送失效参数。更新一项过时 GUI 测试，保留历史几何用例。根 README 只给负责人提供修改对照，不直接修改。
5. 定向回归普通与优化模式，保存新增反例与前后摘要、改动文件哈希和文档检查。完成停止，列出未测范围。无须重跑全部历史实验或物理仿真。

**停止维护的判据。** 配置、几何、布局与结果身份可对账，两类正式入口与现行指南可复现，新增反例由测试锁定。达成后建议转入课题设计，不以继续增加后端或彻底消灭兼容代码为条件。

## 6. 复核记录

本机 [CPU 复核归档](../../../generated/maintenance/infra02_config_scene/20261225_193730_codex_review/) 包含 `check.py`、探针原始输出、测试日志和清单。普通与优化模式对探针的输出在临时目录名归一后相同。动态遮挡使用 env_curobo，车轮与平行夹爪使用 env_isaaclab 的 Python 和离线 USD 0.22.11，均隐藏 CUDA，未启动 Isaac 应用。复核脚本依赖当前本机资产。新版本会改变探针结果，比较时保留原日志。

```bash
D=generated/maintenance/infra02_config_scene/20261225_193730_codex_review
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 python3 -B "$D/check.py"
(cd "$D" && sha256sum --quiet -c manifest.sha256)
```
