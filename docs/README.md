# 文档导航与管理规范

Gemini 和 Codex 共用本页。入口为 [AGENTS.md](../AGENTS.md) 和 [GEMINI.md](../GEMINI.md)。规则只在这里维护。旧交接文件中与本页冲突的存放路径和写作要求已经过期。

## 日常只看根目录

| 入口 | 回答什么 | 何时改 |
|---|---|---|
| [RESEARCH_FRAMEWORK](../RESEARCH_FRAMEWORK.md) | 研究对象、任务边界、整体流程和设计原则 | 与用户讨论确认长期方向后 |
| [PLATFORM_PROGRESS](../PLATFORM_PROGRESS.md) | 目前可以依赖什么，还有哪些关键限制 | 验证范围、可靠性或可用能力发生变化时 |
| [RESEARCH_QUESTIONS](../RESEARCH_QUESTIONS.md) | 哪些研究选择尚未解决，什么证据会改变判断 | 新问题、关键反例或结论状态变化时。保留 Q 编号 |
| [README](../README.md) | 当前代码如何运行、场景和模块如何使用 | 工程入口、依赖或实际能力变化时 |

根目录只维护这四份面向读者的正文。优先更新原段落，首屏呈现当前判断和限制，附关键证据链接。逐批日志、完整指标、对话和任务书留在下层。一次工作可以不改任何根文档。另有 [COMMAND](../COMMAND.md) 供操作查询，旧方案文件名仅用于兼容。

## 实验先按要回答的问题分类

| 目的 | 主报告的位置 | 例子 |
|---|---|---|
| [平台验证](experiments/platform/README.md) | `experiments/platform/<exp_id>/` | 场景或传感器校验、接口等价、权重复现、IK 性能、控制排障、训练环境冒烟、实机采集联调 |
| [研究实验](experiments/research/README.md) | `experiments/research/<exp_id>/` | 给定相同预算，比较补观、原位多搜索和移动底盘的收益。包括规则、优化和学习方法的对照、消融与泛化 |

是否使用强化学习、实机或新网络不决定归类。对同一工作，按主要问题存一份正文，另一处用链接引用。平台反例可启发研究，正式对照单独定义假设和评测协议。研究实验须关联 Q 编号，注明探索或正式对照，报告结果时同步研究索引。平台索引只收值得复用的入口和影响判断的反例。

## 其他资料按用途归档

以下路径相对 `docs/`。没有真实内容前不建空目录。

| 用途 | 目录与示例 | 工具类别 |
|---|---|---|
| 可持续更新的操作指南 | [guides/](guides/) · [基础设施配置指南](guides/infrastructure.md) · [公共源码架构与开发指南](guides/source_architecture.md) · [实机早期验证](guides/20261222_real_hardware_plan.md) · [模块指南快照](research/20261222_module_guide.md) | `guide` |
| 硬件、标定、坐标、接口与数据格式 | [reference/](reference/) · [夹爪参数](reference/PARALLEL_GRIPPER.md) | `reference` |
| 文献精读、方法与开源审查 | [literature/](literature/) | `literature` |
| 组会材料、导师意见与待确认事项 | [meetings/](meetings/)`YYYY-MM/` | `meeting` |
| 已确认的方案取舍与适用条件 | [decisions/](decisions/)`YYYY-MM/` | `decision` |
| 独立技术评审、跨实验审计 | [reviews/](reviews/)`YYYY-MM/` | `review` |
| 会话交接和跨窗口任务书 | [handoffs/](handoffs/)`YYYY-MM/` | `handoff` |
| 论文论证、图表来源与写作素材 | `thesis/`，按论点维护，链接研究实验 | `thesis` |
| 已退役方案与封存记录 | [archive/](archive/)`YYYY-MM/` · [早期工程档案](archive_legacy_codex/) · [旧路径与校验快照](research/README.md) | 只读，无新增报告入口 |

## 两个助手执行同一流程

1. **先查重。** 先按 Q 编号、实验 ID、主题查找已有文档。答疑、无新结论的重复运行、进度播报留在对话或日志。一项可复用结论通常只需一份记录。仅在确需跨窗口继续且现有入口不足时写交接。
2. **再归档。** 新建用下方工具生成。写作使用中文，文件名采用英文小写与下划线，日期按北京时间。指南、参考和论文素材沿用稳定名称，其他新记录为 `YYYYMMDD_HHMM_topic.md`。保留历史编号。文内用仓库相对链接。
3. **让证据可复核。** 开头给出结论、适用条件与未测项。实验写明版本与未提交改动、配置、数据来源与划分、基线、预算、样本与分母、指标、异常和复现路径。区分训练代理、回放、规划、独立复核、连续物理执行与实机结果。注明自主选择或指定探针、在线输入或事后真值。跳过、中止和失败分列。
4. **区分执行与评审。** 执行方标明待复核，评审方注明实际检查的源码、数据、计算与未覆盖部分。未封存时在原文补短评，涉及多组或有重要分歧再建独立评审。已封存时另写勘误或复核，索引优先指向更正。两窗口并行时指定一方汇总共享文件，写前重读，保留另一方成果。
5. **按影响更新。** 有影响才改索引和对应根文档。已提出、已确认、已实现、已验证分开表述。交接提议不自动成为课题决议。结束时运行检查，向用户简报结论、限制和入口即可。

## 生成与检查

在仓库根目录运行。下列示例只预览，实际生成去掉 `--preview`。生成器拒绝覆盖已有文件。填写正文后删除草稿标记与模板占位。

```bash
python3 -B tools/manage_docs.py new platform camera_sync --exp exp99_example --title "采集时间戳核验" --preview
python3 -B tools/manage_docs.py new research view_vs_move --exp exp99_example --question Q12 --title "同预算补观和换位对照" --preview
python3 -B tools/manage_docs.py new handoff camera_session --title "相机采集交接" --preview
python3 -B tools/manage_docs.py check
```

[工具](../tools/manage_docs.py)只依赖 Python 3.10 标准库。检查维护入口、两个助手的规则链接、模板占位、普通 Markdown 行内链接的本地目标和旧兼容链接。外链、锚点、历史封存目录正文和本机产物另行核对。检查通过不代表实验通过。

## 代码、证据与快照

- 脚本和复现命令放在 [launch/experiments/](../launch/experiments/) 下对应 ID 的目录和 `COMMAND.md`。报告引用命令入口。原始数据、日志、权重、批量图表与哈希清单放在 `generated/experiments/<exp_id>/<YYYYMMDD_HHMMSS>_<tag>/`，实机原始记录单独保存。注明本机依赖与恢复方式。
- 新清单只校验需要冻结的当次证据。若需保留当时的总账、指南或命令，先复制成运行目录内的快照，再校验快照。根文档、公共索引和协作规则保持可更新。禁止为消除差异重写旧清单。
- 旧 `docs/research/` 包含哈希锁定的原件与指向新位置的相对符号链接。只从新目录写入，移动前检查引用和清单。退役时保留原始版本、替代入口和必要兼容路径，禁止按日期批量删除。
