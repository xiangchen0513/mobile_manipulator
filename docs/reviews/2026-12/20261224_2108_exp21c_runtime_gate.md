# exp21C 执行入口与传感证据独立复核

2026-12-24 · Q4、Q5、Q12 · HEAD `6839a1d`，有未提交实验代码

**通过平行夹爪 CPU 逻辑、两条轨迹全指令点联合盒重算及指定顺序对照。尚未通过实际运行时接入，不启动 Isaac。** [原报告](../../experiments/platform/exp21_offline_exec_prep/20261224_2100_exp21c_public_exec_and_verify.md)中的 CONFIRMED_CONFLICT 指预测联合盒与地图重叠，不能解释成实物碰撞。继续用方式 B 作为受控试验候选，保留 O→F1 顺序。既有计划无执行资格。

## 可复现的结果

复跑 [21C 定向测试](../../../tests/perception/test_exp21c_public_exec_and_verify.py) 5/5 通过，覆盖 17 个控制场景、原/简化四份拒绝和反序图重核。用 20B 原始轨迹和 21C 保留索引独立生成 120 Hz 命令、核对全部航点时刻，以原预测点与持物参考盒并集的外接盒、公共 FK 和独立 15 轴 SAT 复算有效观测非正体素。

| 项目 | 0035 | 0037 |
|---|---:|---:|
| 简化目标数、命令步数 | 38、2343 | 34、2082 |
| 指令生成时间 | 19.525 s | 17.350 s |
| 微抬联合盒重叠 | 126/127，一格 | 120/121，两格 |
| 抽出与外抬直接重叠 | 0/749、0/270 | 0/562、0/262 |

两种顺序下 0037 的拒绝结论一致。局部证据有变化，不据此推广为全局顺序无关。含等待时间的 22.31/28.01 s 与 20.20/25.30 s 是公式估算，闭合固定加 56 步，滞后情形每个增量再加 18 步，未实跑两条完整计划。方式 B 的 16.34 mm 是 180 步对照末的驱动位置误差，非第 56 步的实测夹持力。

## 影响下一幕的缺口

1. **公共命令与运行时还有差异。** [21C1](../../../launch/experiments/exp21_offline_exec_prep/exp21c1_public_parallel_executor.py) 调用了真实 InProcessCommands，但依赖 CPU 宿主的 base_pose_w、step 返回的全状态、collision_snapshot、read_online_target_observation 和故障注入通知。[SimulationRuntime](../../../mobile_manipulator/sim/runtime.py) 的 robot_state 返回世界位置和 wxyz 四元数，step 返回快照或 None，接触来自 collision_observer.snapshot()。用等价世界位置和四元数替代自定义底盘键，合成正例在入口被拒。第 10 步返回 None 时抛 TypeError。尚无同幕新计划路径。
2. **有执行反例。** 合成夹具返回 valid=False、ready=False、contact_safety=None 仍走完 2502 步。微抬时双指从原物体切换至另一物体且持续接触，也被判完成。现逻辑每步仅检查双指有共同对象，未跨步锁定身份。正常接触不证明抓对类别。共享接触保护不包办任务级误抓判定。
3. **零下发掺入格式错误。** [21C2](../../../launch/experiments/exp21_offline_exec_prep/exp21c2_full_simplified_verify.py) 四条 gate_errors_head 同时出现非法模式 shelf_horizontal_extract_then_post_lift、最终航点未核验、感知状态 None。21A 入口要求 shelf_extract、verified_on_final_dispatched_waypoints 和 final_perception_b2_status。另有有效冲突和权限拒绝。原稠密摘要仍写死 independent_geom_ok=True。将两条审计副本的 per_segment 置空，derive_verdict_from_audit 均误判 LIMITED_OFFLINE_PASS，移除三段 SAT 则降为证据不足。这是离线裁决缺陷，物理权限始终关闭。
4. **球心检查与完整体积口径不同。** 21C2 使用最近体素球心读数。抽查相同构型、相同球半径、零附加扫掠，调用[公共核验器](../../../mobile_manipulator/planning/pregrasp_safety_verifier.py) evaluate_spheres_against_esdf_volume。0035 预抓末夹指可信自由数从 24/32 降至 11/32，0037 微抬末从 22/32 降至 11/32。独立全指令点复算，两图尺寸均为 0.80×0.80×0.60 m，底盘和 link1–3 球心全在图外，link4 球心仅 15820/28176 和 14958/25044 图外（含各段首点）。0035 腕部球心无越界，球体仍有 291 次越界。前述重算没有证明完整连续时间安全。
5. **旧检查需要对齐。** 21C2 在开度段只合并几何状态，运动段自碰阈值从 20C 的 3 mm 变为 2 mm，且未完整移植预抓目标代理、进指掌部和点云替代检查。两条现有轨迹仍被拒，不能把这套简化判据直接用于新轨迹。

## 复现与处置

本机目录 `generated/experiments/exp21_offline_exec_prep/20261224_210700_codex_review_21c/`。仓库根目录设 `PYTHONPATH=.`、`OPENBLAS_NUM_THREADS=1` 和空 CUDA_VISIBLE_DEVICES，使用 python3 -O -B 分别运行 probe.py、coverage.py、sat.py。probe 仅用合成夹具走正例，未放行旧计划。8 份归档清单、21 项保护文件及 18 项输入均一致。未重跑 GPU、Isaac、实机或全部历史测试。

后续按[21D 任务书](../../handoffs/2026-12/20261224_2108_gemini_exp21d.md)完成同一入口的离线联调。受控物理试验与全传感自主通过分开评估。当前不授权绕过已有冲突或启动仿真。
