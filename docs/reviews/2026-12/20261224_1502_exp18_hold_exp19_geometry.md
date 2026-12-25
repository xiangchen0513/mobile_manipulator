# exp18 驻车中止与 exp19 底盘漏检联合复核

2026-12-24 · Codex 独立复核 · 平台验证 · HEAD 6839a1d 含工作区未提交修改

复核[第三轮驻车报告](../../experiments/platform/exp18_sync_observation/20261224_1425_exp18_base_hold.md)与[碰撞几何预检](../../experiments/platform/exp19_geometry_precheck/20261224_1453_exp19_geometry_precheck.md)。**保留驻车方案，允许继续准备同路线纯观察验收。预抓核验存在可复现漏检，禁止据此进入物理执行。** 本轮只做 CPU 复核，未启动仿真。两项任务的后续见[任务书](../../handoffs/2026-12/20261224_1502_gemini_exp18_finish_exp19_base.md)。

## exp18 的中止发生在哪里

- 逐步复算第二、三轮 JSONL。第 117–1185 步的共同时间段内，XY 峰值 15.090 → 0.606 mm，绝对偏航峰值 0.2806° → 0.0223°。第三轮包含初始稳定期的全程 XY 峰值为 2.094 mm。仅一个同路线片段，无法外推完整往返效果或统计显著性。
- 第 116 步 F0 的 NPZ、帧序列、采样与读回步核验通过。该幕中止，O、F1 缺失，18C 正式配对未测。第二轮 O 不可补入。
- 用真实 [InProcessCommands](../../../mobile_manipulator/sim/commands.py) 与 ArmTargetState，按逐步实测关节角回放，安全票据固定，未重算动力学。第 117 步提交臂命令 72，计划 1068 步。1183 步 executing，1184 步 HOLD、误差约 0.001952 rad、succeeded，1185 步查询抛 KeyError 72。
- 原因是调用方对成功结果的保留期限做了错误假设。命令表按插入顺序保留最近 128 条和仍活动的命令。成功后臂命令不再受活动保护，下一次驻车提交即可淘汰它。[等待函数](../../../launch/experiments/exp18_sync_observation/run_18b_sync_observe_c06_isaac.py#L903)却在整个稳定窗口反复查询。实验侧应一次接收有效成功回执，继续用每步实时反馈判稳。成功前查不到仍须中止。无需扩容、停驻车或改公共控制。
- [场景预检](../../../launch/experiments/exp18_sync_observation/precheck_18b_c06.py)加载了场景物体，调用 check_path 时仍默认只验臂和夹爪。显式检查 6 个底盘形状，建场最小净空 592.835 mm，C06 标称和 10 个漂移采样位姿全部通过，最小 292.835 mm。仅限离散位姿和已列场景物体，未证明整个连续偏移区域安全。

## exp19 的漏检有多确定

[静态障碍循环](../../../mobile_manipulator/planning/pregrasp_safety_verifier.py#L906)直接跳过 base。[USD 校验器](../../../mobile_manipulator/scene/usd_collision_validator.py#L408)的 check_path 默认也不包含 base，但支持显式指定。需区分两个入口。

取 exp17 B2 0038 首航点重复两次，开度 57.45 mm。读入 19A 障碍坐标，独立计算 170 球到障碍盒的净空，切换 USD 检查组。另在全覆盖 20 mm 合成网格上保留 exp17 预测目标代理、预期起点及默认 require_sensor_evidence，调用公共核验器。原 19A 静态对照使用声明策略且关闭目标代理要求，以下是增补实验。

| 障碍 | 最近球净空 mm | 显式含底盘的参考盒间距 mm | 仅 ESDF | 同时列为已知静态障碍 |
|---|---:|---:|---|---|
| 指尖薄片 | +3.043 | −1.617 | 有限离线通过 | 冲突 |
| 腕部邻物 | +4.910 | −2.886 | 有限离线通过 | 冲突 |
| 底盘原生 Cube 角部 | +5.683 | −5.834 | 有限离线通过 | **有限离线通过** |

底盘反例有 8 个负距离采样点。仅查臂和夹爪时最近外部间距为 +101.773 mm，加入 base 立即定位 mesh_0/box 穿透。严格图外策略无法补偿机器人几何漏检。指尖和腕部使用参考盒，真实凸包穿透待核。该 20 mm 网格中指尖薄片没有负距离采样点，不能把全部误差都归给碰撞球。未全面复算各连杆的表面间隙上界，未测真实运动碰撞。

## 图外统计的口径勘误

从 61 个航点重新细分并用 FK 重建中点和扫掠膨胀，152 个样本共 25,840 次检查。越界并集 13,859 次，涉及 102 个独立球。两套拆分的分母相同。

| 边界定义 | 球心越界 | 仅原始球越界 | 仅膨胀越界 |
|---|---:|---:|---:|
| 球心用可插值范围，球体用物理盒，与原报告一致 | 13,574 | 272 | 13 |
| 球心和球体均用物理盒 | 13,479 | 367 | 13 |

[插值查询](../../../mobile_manipulator/perception/mappers/esdf_grid.py#L237)以最外层体素中心为界。10 mm 体素形成 5 mm 边缘带，95 次球心在物理盒内却越出可插值范围。不能把这 95 次当成已知自由。图内未知和图外可同时发生。自碰检查的连杆对还需区分相邻结构与刻意排除项，不能仅凭配对占比认定缺陷。

## 可复查证据

复核前 11 份历史和本轮清单均通过。定向 CPU 测试 54/54 通过，既有测试未覆盖这次真实命令历史淘汰。复核脚本与日志位于本机忽略目录，不纳入 Git。由项目根执行以下命令，旧日志保留。

```bash
O=generated/experiments/exp18_sync_observation/20261224_145930_codex_review_r3
(cd "$O" && sha256sum -c manifest.sha256)
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" python3 -O -B "$O/replay18.py"
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" python3 -O -B "$O/review19.py"
```
