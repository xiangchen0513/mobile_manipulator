# 平台验证索引

查实现是否工作、哪里失效、运行代价与验证范围。常规回归留在各实验目录。只在出现新的能力、重要反例或替代结论时更新本索引。研究对照见[研究实验](../research/README.md)。

| 关心什么 | 从哪里查 |
|---|---|
| exp21E 同幕双视真实后端离线联通。4 条中 3 条规划失败，0037 以微抬联合盒重叠 120/121 拒绝。静障绑定、候选对账及成功判定仍有反例 | [独立复核与阶段结论](../../reviews/2026-12/20261225_1337_exp21e_closeout.md) · [21E 原报告](exp21_offline_exec_prep/20261225_1326_exp21e_real_backend_closeout.md) |
| exp21D 四份旧计划拒绝可复现。单幕模拟入口可混入异幕结果，保持记录缺失仍可能误报成功，实际后端尚待联通 | [独立复核与反例](../../reviews/2026-12/20261224_2213_exp21d_readiness.md) · [21D 平台报告](exp21_offline_exec_prep/20261224_2156_exp21d_runtime_and_entry.md) |
| exp21C 平行夹爪 CPU 逻辑、全指令点联合盒冲突及 0037 顺序对照可复现。实际运行时适配、计划字段和球体积证据仍需补齐 | [独立复核与反例](../../reviews/2026-12/20261224_2108_exp21c_runtime_gate.md) · [21C 原报告](exp21_offline_exec_prep/20261224_2100_exp21c_public_exec_and_verify.md) |
| exp21B 简化后指令生成 19.525 / 17.350 s，原计划仍拒绝。夹爪配置、接管与失抓监测需修正，两格对掩膜边缘敏感，全图存在顺序差异 | [独立复核与反例](../../reviews/2026-12/20261224_2029_exp21b_execution_map.md) · [21B 原报告](exp21_offline_exec_prep/20261224_2018_exp21b_exec_and_map.md) |
| exp21A 合成夹具 35 个臂目标顺序正确，但闭合超时仍报成功，中止后旧命令可继续推进。两份真实计划均已拒绝 | [独立复核与反例](../../reviews/2026-12/20261224_1952_exp20d_21a.md) · [原始模拟报告](exp21_offline_exec_prep/20261224_1944_exp21a_offline_exec_prep.md) |
| exp20D 持物缺失和未闭合误判已修复。0035、0037 静障检查通过，但微抬联合盒与地图重叠，圆柱排除归因有误 | [复核与地图勘误](../../reviews/2026-12/20261224_1952_exp20d_21a.md) · [exp20D 绑定修复与联合持物/失抓补验](exp20_full_grasp_chain/20261224_1944_exp20d_recheck.md) · [独立复核与反例](../../reviews/2026-12/20261224_1918_exp20_chain.md) · [原始规划与核验报告](exp20_full_grasp_chain/20261224_1754_exp20_full_grasp_chain.md) |
| 底盘已知静态穿透可由实验侧补查拦截；exp19D 已在实验侧分离外碰与自碰归因（四格对照通过），仅 ESDF 障碍与图外未建模障碍仍有漏检（公共核验器未改） | [18D、19D 复核及货架接口勘误](../../reviews/2026-12/20261224_1717_exp18d_19d_pre20.md) · [exp19D 外碰与自碰归因修正](exp19_geometry_precheck/20261224_1659_exp19d_base_attribution_fix.md) · [第四轮复核与勘误](../../reviews/2026-12/20261224_1649_exp18_r4_exp19c.md) · [exp19C 补查](exp19_geometry_precheck/20261224_1641_exp19c_base_static_check.md) · [exp19 几何预检](exp19_geometry_precheck/20261224_1453_exp19_geometry_precheck.md) · [驻车与底盘独立复核](../../reviews/2026-12/20261224_1502_exp18_hold_exp19_geometry.md) |
| C06 三帧连续采集完成；exp18D 完成 0030 腕部/夹指盲区回投归因（夹指缺口全在双帧视场外，腕部 95.9% 在视场外/近距/相机后方）、88→61.77 mm 开度扫描与第四轮独立勘误 | [18D、19D 复核及货架接口勘误](../../reviews/2026-12/20261224_1717_exp18d_19d_pre20.md) · [exp18D 盲区归因、开度扫描与第四轮勘误](exp18_sync_observation/20261224_1709_exp18d_blindspot_opening.md) · [第四轮复核与勘误](../../reviews/2026-12/20261224_1649_exp18_r4_exp19c.md) · [exp18 首轮报告](exp18_sync_observation/20261224_1240_exp18_sync_observation.md) · [独立复核与新增反例](../../reviews/2026-12/20261224_1246_exp18_observation.md) · [第二轮补验与 C06 实采复测](exp18_sync_observation/20261224_1337_exp18_resume.md) · [第二轮漂移与补观复核](../../reviews/2026-12/20261224_1346_exp18_drift.md) · [第三轮驻车保持与回放补验](exp18_sync_observation/20261224_1425_exp18_base_hold.md) · [驻车与底盘独立复核](../../reviews/2026-12/20261224_1502_exp18_hold_exp19_geometry.md) · [第四轮三帧连续实采与正式单/双视对照](exp18_sync_observation/20261224_1633_exp18_r4_complete.md) |
| 距离场局部可信度修正、原始 RGB-D 全新重规划、新旧溯源拦截与同步采集接口 | [exp17 距离场可信度修正、原始RGB-D全新重规划与同步采集接口](exp17_fresh_replan/20261224_1148_exp17_fresh_replan.md) · [独立复核及采集反例](../../reviews/2026-12/20261224_1203_exp17_fresh_replan.md) |
| 机器人本体深度过滤、预抓轨迹独立安全核验（拦截 GPU 未知边界误放）与单一离线回放入口 | [exp16 机器人本体过滤、预抓轨迹独立安全核验与统一离线回放](exp16_replay_safety/20261224_1049_exp16_replay_safety.md) · [独立复核与净空反例](../../reviews/2026-12/20261224_1055_exp16_distance_evidence.md) |
| 类别驱动实例分割（YOLOE/YOLO26）、双后端三维 ESDF（cuRobo V2 / `nvblox_torch`）与规划端三层接入验证 | [exp15 类别驱动实例分割、双后端三维 ESDF 建图与 cuRobo V2 规划接入验证](exp15_rgbd_mapping/20261223_1503_rgbd_mapping_and_category_seg.md) · [独立复核，离线接口有条件通过](../../reviews/2026-12/20261223_1547_exp15_perception_mapping.md) · [15D/15E/15F 接口修正、预测预抓位与动态建图补验](exp15_rgbd_mapping/20261224_0803_exp15_offline_verify.md) · [独立复核与新增反例](../../reviews/2026-12/20261224_0930_exp15def_pregrasp_limits.md) · [15G–I 观察限位、统一感知校验与插值动态语义补验](exp15_rgbd_mapping/20261224_1006_exp15_view_gate_interp.md) · [阶段复核与夹指观测覆盖](../../reviews/2026-12/20261224_1014_exp15ghi_progress.md) |
| 给定类别后能否找到目标并建图 | [按类分割与受控掩膜的双视对照](../../reviews/2026-12/20261223_1241_category_local_map.md) · 马克杯未支持，盒类存在漏检 |
| 重构后单目标连续取出已复核，严格接触为离线重判，活动邻物落地分类待补 | [exp13 单幕连续物理抓取验收与接触及翻转修正](exp13_refactor_regression/20261222_1800_continuous_grasp_check.md) · [补充复核，观察及转移存在软限位越界](../../reviews/2026-12/20261224_0930_exp15def_pregrasp_limits.md) |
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
