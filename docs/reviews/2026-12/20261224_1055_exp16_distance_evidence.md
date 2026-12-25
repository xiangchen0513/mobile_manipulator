# exp16 离线核验与距离场可信度复核

2026-12-24 · review · Q2、Q3、Q12 · 离线回放通过，执行条件未满足

[任务书](../../handoffs/2026-12/20261224_1017_gemini_exp16_replay_safety.md) · [执行报告](../../experiments/platform/exp16_replay_safety/20261224_1049_exp16_replay_safety.md)

基线 6839a1d 加未提交工作区。CPU 独立重跑 31 项测试通过，原目录 generated/experiments/exp16_replay_safety/20261224_102800_exp16_replay_safety/ 清单 43 项通过，索引更新前改动清单有记录的文件哈希相符。检查了[本体过滤](../../../mobile_manipulator/perception/robot_body_filter.py)、[球体积核验](../../../mobile_manipulator/planning/pregrasp_safety_verifier.py)、[回放编排](../../../mobile_manipulator/evaluation/offline_replay_safety_pipeline.py)与分场景明细，未重跑 GPU、仿真或实机。

## 已通过的部分

从 exp15 瓶子主图调用 evaluate_spheres_against_esdf_volume，在 (0.9275, 0.055, 0.485) m 复现原始插值 +2.489 m。半径 20 mm 触发地图冲突并涉及 44 个未知格，半径 1 mm 仅缺证据，均未放行。报告中 6 条去罐轨迹放回含罐主图均被拦截。杯、瓶原 4 条主轨迹无一通过，C06 两条过滤图对照也均缺证据。

C06 的 (0.885, 0.055, 0.605) m 处在未过滤 B2 图为 −180.55 mm。剔除 183 个疑似指尖像素后同位置 observed=False，原始值为未知填充值 10 m。只能确认此处失去障碍观测，不能宣称已经观测为空闲。瓶子存在约 19.48 mm / 2.37° 的同步偏差，保留为异常样本。两组均为仿真回放。未使用实测夹爪开度验证过滤精度。

## 新反例与结论限制

用 16c/maps/b2_nvblox/C06_front_mid_1view_robot_filtered.npz，按 xyz 轴序、零基索引，对相邻且 observed_mask 都为真的体素计算有符号距离差的绝对值。网格间隔为 10 mm，沿 x、y、z 分别有 5、5、959 对差值超过 20 mm。B1 同口径分别有 2、2、924 对。

- B2 的 (69,76,7) 和 (70,76,7) 分别给出 −2.00 m 和 −0.01 m。须追查截断、符号和有效性语义，不能视为实际穿透深度。
- B2 的 (46,49,8) 与 (46,49,7) 分别为 +22.36 mm、−20 mm。对前者世界中心 (1.115, 0.095, 0.505) m 放半径 8 mm 球，核验器报 vol_known_free=True，vol_min_free_clearance_m=0.01436。若相信相邻负值中心确为障碍内点，净空至多 10−8=2 mm。两种解释不能同时成立。该反例说明净空下界不可信，尚不能据此判定真实碰撞或原轨迹漏碰。

两个导出场均不能无条件套用精确距离函数的 1-Lipschitz 性质。核验器中点膨胀包络与障碍相交也可能是保守拦截。应区分直接几何交叠、包络风险和地图不一致，保留拒绝结果，避免声称精确物理穿透。当前回放还按是否应用本体过滤判定需重新生成，且默认起点可来自轨迹自身。新流程需依据实际观测、地图及规划输入版本判断新旧。
