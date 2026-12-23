# 平台验证索引

查实现是否工作、哪里失效、运行代价与验证范围。常规回归留在各实验目录。只在出现新的能力、重要反例或替代结论时更新本索引。研究对照见[研究实验](../research/README.md)。

| 关心什么 | 从哪里查 |
|---|---|
| 给定类别后能否找到目标并建图 | [按类分割与受控掩膜的双视对照](../../reviews/2026-12/20261223_1241_category_local_map.md) · 马克杯未支持，盒类存在漏检 |
| 重构后单目标连续取出已复核，严格接触为离线重判，活动邻物落地分类待补 | [exp13 单幕连续物理抓取验收与接触及翻转修正](exp13_refactor_regression/20261222_1800_continuous_grasp_check.md) |
| exp12 第三轮与 exp13 最新独立复核 | [独立评审与新增反例](../../reviews/2026-12/20261222_1652_exp12_exp13_independent.md) |
| exp12/exp13 离线证据勘误与反例闭环 | [exp13 抓姿前筛、接触审计、历史影响与候选库身份勘误](exp13_refactor_regression/20261222_1736_offline_evidence_errata.md) · [exp12 相机量测请求校验勘误](exp12_real_offline/20261222_1736_metrology_request_errata.md) |
| 重构后输入错配修复、多环境网络/双规划器、多站位/候选库、USD/Isaac 冒烟及控制持物复核 | [exp13 重构回归、观测与抓姿一致性及执行偏差复核](exp13_refactor_regression/20261222_1616_refactor_regression_audit.md)（读取前筛/接触/历史审计结论请先看上方勘误） |
| 实机采集前严格验收、相机量测与机械臂坐标核对 | [exp12 实机离线验收入口、四反例闭环与 A/B/C 验证](exp12_real_offline/20261222_1311_real_offline_audit_metrology_fk.md)（量测请求反例修正见上方勘误） |
| 当前模块、实机数据与测试边界 | [exp11 两轮验收、实拍回放、旧测试差异](exp11_module_check/README.md) |
| 控制与持物 | exp10 [前馈中止](exp10_batch7/20261222_1023_7ab.md) · [刚性持物假设](exp10_batch7/20261222_1028_7f.md) |
| 几何筛选、批量 IK 和规划 | exp10 [筛选召回](exp10_batch7/20261222_1025_7cd.md) · [耗时与分支损失](exp10_batch7/20261222_1026_7e.md) · exp09 [cuRobo 能力矩阵](exp09_batch6/20261221_2342_matrix.md) |
| 超宽件、杯壁和候选预算 | [exp08 第五批](exp08_batch5/) · [exp07 第四批](exp07_batch4/) · [exp06 第三批](exp06_batch3/)。统计自主成功前先看[第三批勘误](exp07_batch4/20261221_1625_errata.md) |
| 早期适配与物理反例 | [exp05 cuRobo 与联合验证](exp05_curobo/) · [VGN](exp05_vgn/) · [exp04 回放与碰撞诊断](exp04_batch1_diag/) |
| 场景、资产与对照 | exp04 [货架开发集](exp04_rack_dev/) · [随机布局](exp04_random_dev/) · [YCB](exp04_ycb_assets/)。原位搜索与换位对比先读[预算勘误](exp04_rack_dev/20261217_search_vs_base_move_errata_report.md) |
| 观察与移动基线 | exp03 [规则策略](exp03d_mobile_joint_greedy/) · [多视角融合](exp03c_occlusion_fusion_maps/) · [观测生成抓姿](exp03b_observed_grasp_candidates/) |
| 早期机械臂验证 | exp03 [货架可达](exp03a5_shelf_reachability/) · [多角度物理抓取](exp03a_multiangle_physics_grasp/) · [exp02 ComfortRM4D](exp02_rm4d_comfort_map/) |

[统一管理规则](../../README.md) · [当前平台进度](../../../PLATFORM_PROGRESS.md)
