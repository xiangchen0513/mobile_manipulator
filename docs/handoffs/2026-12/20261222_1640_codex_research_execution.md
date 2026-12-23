# Codex 实验评审与 Gemini 调度交接

2026-12-22 · handoff · 首次接手时适用 · Q3、Q4、Q5、Q12

## 任务与范围

课题《受限操作环境下移动机械臂自主抓取方法研究》。先读 [AGENTS.md](../../../AGENTS.md)、[文档规范](../../README.md)、[平台进度](../../../PLATFORM_PROGRESS.md)、[研究问题](../../../RESEARCH_QUESTIONS.md)与[研究框架](../../../RESEARCH_FRAMEWORK.md)。不必重读全部对话。

- **新 Codex 窗口**负责持续推进实验，独立核查源码和原始记录、设计对照、评审 Gemini 结论，给用户可转发的下一轮任务。Gemini 主要负责开发和实验执行。先看证据，再决定下一批是否值得做。
- **原 Codex 窗口**只与用户讨论课题方向，集中修订长期文档。并行期间，新窗口把复核意见写在对应报告或评审记录中，暂不改四份根目录正文，避免两边同时写。用户确认规划窗口收尾后，新窗口重读当前文件，按已确认方向和已核实证据合并进度、问题与工程说明，接手后续维护。不要用旧版覆盖讨论成果。
- 任务始于到达工作区，主要场景为 50 cm 开放桌面与受限货架。主动感知、站位、抓姿和执行的协同仍在讨论。暂不把 PPO、RM4D、特定生成器或创新点定为既定路线。实机先做只读验证，CarNav 只读，未授权连接或控制设备。第七批全程前馈因保护中止，保持暂停。

## 已完成和证据

交接时分支为 `research/active-view-ppo`，HEAD 为 `76b410c`，有大量未提交和未跟踪成果，原始数据在 Git 忽略的 `generated/`。先核实当前状态并保留现场。**Gemini 已报告 exp12 第二轮和 exp13 完成，等待独立评审。两份旧任务书只表示当时要求，不要从头重做。** 根目录进度尚未计入本轮交付。

| 待评审工作 | 文档与执行入口 | 本机产物，相对 `generated/experiments/` |
|---|---|---|
| exp12 实机离线验收第二轮 | [原任务](20261222_1253_gemini_real_offline.md) · [两轮报告与首轮反例](../../experiments/platform/exp12_real_offline/20261222_1311_real_offline_audit_metrology_fk.md) · [命令](../../../launch/experiments/exp12_real_offline/COMMAND.md) | `exp12_real_offline/20261222_145835_real_offline_verify/`，首轮独立探针在同级 `20261222_134315_codex_review_1TMIaB/` |
| exp13 重构回归 13A–F | [验收要求](20261222_1458_gemini_post_refactor_validation.md) · [主报告](../../experiments/platform/exp13_refactor_regression/20261222_1616_refactor_regression_audit.md) · [命令](../../../launch/experiments/exp13_refactor_regression/COMMAND.md) | `exp13_refactor_regression/20261222_1510_exp13_validation/`，原错配探针在同级 `20261222_145921_codex_input_0TcJ19/` |

## 下一步和停止条件

1. 先做只读核查和必要的 CPU 小样本复算。旧清单按对应源码快照检查，复跑写入新目录。区分已复现、只核过记录、未验证。无需为评审重复启动 Isaac 或训练。
2. exp12 复核来源与格式、布尔配置、超差退出码、单会话跨帧变化和边缘混深。旧探针对应首轮 API，若接口变化，用等价输入复测并保留原脚本。实拍旧录像没有带臂反馈和卡尺真值，合成通过不能证明现场标定精度。
3. exp13 优先核查 13A 历史影响分母与证据缺失、13C 是否确为同一抓姿跨站位、13D 公共执行函数实际调用及完整接触记录。目录含多版 13D/13E 输出，核对各次尝试、停止原因与最终统计。复核 13B 配对口径、13E 后验阈值与持物真值上限、13F 已知解来源和预抓至抓取的连通定义。单幕通过不能说明普遍成功率。
4. 向用户简报可信结论、最高优先级缺口及下一轮 Gemini 提示词。若有影响大方向的发现，单列“供规划窗口讨论”并给出证据路径，无需搬运整批日志。若用户已确认规划收尾，则同步维护根目录并检查链接。
