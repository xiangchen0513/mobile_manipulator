# 研究实验索引

面向组会、课题判断与论文复核。每组保留一个入口，列出问题编号、比较对象、结论适用范围、证据等级和报告链接。有负结果或中止也保留。跨目录只链接一次。

## 正式对照

本次整理未把已有平台测试升格为论文主实验。后续按[研究问题](../../../RESEARCH_QUESTIONS.md)收录，区分探索、正式对照、独立复核和已更正。规则、优化、学习方法按同一原则归类。

## 早期探索

| 关联问题 | 证据与边界 |
|---|---|
| Q4、Q7 固定观测下原位搜索 vs 换站规划 | [exp14 固定双视站位对照](exp14_fixed_observation_base/20261222_1816_fixed_observation_base.md) · [独立复核与失败定位](../../reviews/2026-12/20261223_1236_exp14_fixed_observation.md)（小样本 CPU 离线探索）。仅评测离线规划机会（C06/C10 双视 + 解析/EdgeGrasp 缓存，预算 16），未测底盘通行、未知区障碍与物理执行 |
| Q10 主动观察是否需要学习 | [exp01 固定底盘 PPO](exp01_stage1_fixed_base/20261212_1210_ppo_4096_report.md) 使用早期桌面场景。训练代理和物理验收分别报告，不能外推到移动货架任务 |

## 可供设计对照的平台证据

- **Q4 候选与预算**　[混合候选及留出布局](../platform/exp08_batch5/20261221_1906_5cde.md)有助于分开看生成覆盖、预算内命中和泛化。
- **Q5 取出是否可靠**　[把杆抓姿对照](../platform/exp10_batch7/20261222_1028_7f.md)提示检查持物转动与实际退出净空。三条记录不足以确定因果。
- **Q6–Q9 何时移动**　[早期规则策略复核](../platform/exp03d_mobile_joint_greedy/20261217_exp03d_m2d5_stage_review_report.md)与[搜索预算勘误](../platform/exp04_rack_dev/20261217_search_vs_base_move_errata_report.md)提示比较换位收益时控制原位计算预算。

[统一管理规则](../../README.md) · [平台验证](../platform/README.md)
