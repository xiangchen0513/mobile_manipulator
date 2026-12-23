# 平台进度

**2026-12-22**　模块重构已完成两轮离线验证，重构后尚未复验物理执行。exp12 实机数据工具已独立复跑，可用于离线诊断。现场新采集和机械臂实测仍待验证。

| 环节 | 已有证据 | 尚不能据此判断 |
|---|---|---|
| 场景与接口 | 开放桌面、受限货架已有正式入口。完成旧场景对照和部分算法配对。[两轮验证](docs/experiments/platform/exp11_module_check/README.md) | 所有环境、所有轨迹逐点等价或已通过重构后 PhysX 验收 |
| 相机与实机 | 两组旧 D435 录像可复算平面与长度。新采集格式和机械臂坐标核对做过合成测试。[exp12 复核与反例](docs/experiments/platform/exp12_real_offline/20261222_1311_real_offline_audit_metrology_fk.md) · [实机方案](docs/guides/20261222_real_hardware_plan.md) | 命令成功即可认定坐标核对通过、同一视角已停稳或绝对尺度可信。来源校验、配置、混合深度等仍需补强 |
| 抓取与选姿 | 重构前有单侧杯壁、超宽件把杆的物理取出案例。[第五批](docs/experiments/platform/exp08_batch5/20261221_1907_5bf.md) · [第六批](docs/experiments/platform/exp09_batch6/20261221_2341_6cd.md) | 指定探针和预算内自主首选具有同一成功率，或对新布局可靠 |
| 可达性与规划 | 已验证批量 IK、几何筛选和部分完整规划。[能力矩阵](docs/experiments/platform/exp09_batch6/20261221_2342_matrix.md) · [分支损失](docs/experiments/platform/exp10_batch7/20261222_1026_7e.md) | 可省略独立碰撞审计、固定一种求解器或证明必须移底盘 |
| 执行与持物 | [全程重力前馈触发保护](docs/experiments/platform/exp10_batch7/20261222_1023_7ab.md)，试验保持中止。[把杆抓取退出净空](docs/experiments/platform/exp10_batch7/20261222_1028_7f.md)曾被刚性模型高估 | 静态误差改善可以保证动态跟踪，或刚性附件覆盖全部持物运动 |

研究选择见[问题清单](RESEARCH_QUESTIONS.md)。查细节可从[平台验证索引](docs/experiments/platform/README.md)进入。[截至本次整理的完整旧账本](docs/research/PLATFORM_PROGRESS.md)保留逐批记录及当时的方案。
