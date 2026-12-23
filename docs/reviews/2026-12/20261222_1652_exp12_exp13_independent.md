# exp12 第二轮与 exp13 重构回归独立复核

2026-12-22 · review · Codex · Q3、Q4、Q5、Q12

## 18:06 追加复核 · C02 单幕连续验收

**通过单目标受控验收，可以结束本轮重构回归。** 核对[验收报告](../../experiments/platform/exp13_refactor_regression/20261222_1800_continuous_grasp_check.md)、[实验脚本](../../../launch/experiments/exp13_refactor_regression/run_13d_continuous_grasp_check.py)、启动日志、原始 JSONL 与清单。未重开 Isaac。两组集成测试共 14 项通过，旧探针的 5 个反例均已拦截，最后一个翻转冲突按预期抛出 ModuleConfigError。

- 建场复位一次，观察结束记录的关节角与规划起点相符，脚本调用公共执行器。36–3013 步及 821–16082 号事件连续。根据记录的盒心、四元数、76 × 56 × 95 mm 盒体及 0.90 m 货架前沿独立算角点。抽出末余量 40.28 mm，保持 240 步（2 s）最小抬升 124.01 mm、最小余量 41.03 mm。与原逐步余量最大偏差小于 0.006 mm，符合姿态存储精度。
- 实时严格判定 unknown，补分类后离线 pass。逐步核对同一组 19 个非目标物体全程在地面，另有轮地、目标与底板、双指与目标接触。原始新增事件中也未见其他接触对。保护状态全程 NORMAL，未测冲量。理想定位、受控掩膜、无活动邻物，不能外推自主成功率。
- **下次多物体物理试验前处理。** [接触分类](../../../mobile_manipulator/evaluation/contact_audit.py)对非目标场景物与地面接触未检查是否停放。合成抽出段 Obj_can、Obs_barrier_tall 落地均判 pass，目标 Obj_box 落地判 fail。应限于明确停放清单，活动邻物掉落应失败，身份不明应保留未知。这是分类边界，未发现本幕发生邻物掉落。

本机原始目录为 generated/experiments/exp13_refactor_regression/20261222_1755_continuous_grasp_check/。独立复核目录为 `generated/experiments/exp13_refactor_regression/20261222_180456_codex_continuous_review_Hf59lS/`，含 check.py、neighbor.py、对应输出、旧探针复测及测试日志。下一轮见[固定观测下的站位对照任务书](../../handoffs/2026-12/20261222_1805_gemini_fixed_observation_base.md)。

## 17:45 追加复核 · exp12 第三轮与 exp13 勘误

**离线主流程可用，连续物理验收仍欠一次有效记录。** 已独立复跑 [exp12 第三轮](../../experiments/platform/exp12_real_offline/20261222_1736_metrology_request_errata.md)和 [exp13 勘误](../../experiments/platform/exp13_refactor_regression/20261222_1736_offline_evidence_errata.md)的 13A、13B/C 和 13D 离线检查。42 项测试、11 份清单均通过，13A、13B/C、13D 的 JSON 与提交记录逐字节相同。未启动仿真，未重跑 GPU、13E/F 或实机。

- exp12 新增的 9 种非法请求均退出 3，旧录像两组可读。旧探针按新错误结构调整取值后复测，重名、空配置、同像素端点均被拒。先收尾，等真实带臂记录再推进。
- 先前的缓存倒序覆盖及候选身份替换均被拒。独立按真实翻转、四段碰撞结果及持物检查重计 12 组 288 条候选记录。C02 解析、C08 缓存本轮各送规 16 条，分别有 8 和 1 条合格，未物理执行。旧轮 C08 的预算为 32。两幕多站位解析前筛仍无合格候选。历史五份归档均有缺项。
- **表格勘误**　对照原回放和本轮 13bc JSON，C06 的 v1 是 y=+0.140069 m，v2 是原位转约 −16°，v3 为 (0.329768, −0.120055, +0.244471 rad)。执行报告手填站位有误。12 组均不可提交不变。13D 初版第二次复位的描述缺少同包原日志，只能确认报告空缺。
- **新增反例**　临时给 C02 固定用例限定仅翻转，调用方指定不翻转，仍得到可提交。新接触记录器遇到中间或末尾漏事件、错误类型的接触对列表仍报完整且通过。只提供掌部碰目标的 0.15 N·s 合成冲量时，明细识别为意外，汇总仍通过。这些是离线构造的反例，不说明旧仿真发生过碰撞。未发现需要重做架构的依据。

本机证据在 `generated/experiments/exp12_real_offline/20261222_174429_codex_errata_review_tbLYFO/` 与 `generated/experiments/exp13_refactor_regression/20261222_174352_codex_errata_review_qWazqW/`。后者 check.py 和 check.txt 为独立复算与新增反例。详见[下一轮任务书](../../handoffs/2026-12/20261222_1745_gemini_continuous_grasp_check.md)。

## 16:52 首次复核

**结论为有条件采用。** 可以继续用这套平台做离线回放、可替换模块对照、指定抓姿规划与执行排障。重构后的公共执行器有一幕 C02 物理取出与保持证据。暂不采信“严格零异常接触”“C06 换位得到可提交抓姿”“历史结果确认零影响”。没有新实机精度、端到端自主成功率或学习收益证据。

## 评审对象与版本

- 接手时 `research/active-view-ppo`，HEAD `76b410c` 为重构前基线。暂存区空，短状态按路径条目计 M 44、D 75、T 23、未跟踪 81（目录折叠）。当前源码含重构及未跟踪模块，不能只按 HEAD 复现。未改长期正文、算法、资产或原始清单。
- 对照[交接](../../handoffs/2026-12/20261222_1640_codex_research_execution.md)、[原验收要求](../../handoffs/2026-12/20261222_1458_gemini_post_refactor_validation.md)、[exp12 报告](../../experiments/platform/exp12_real_offline/20261222_1311_real_offline_audit_metrology_fk.md)与[exp13 报告](../../experiments/platform/exp13_refactor_regression/20261222_1616_refactor_regression_audit.md)。本机原件在 `generated/experiments/` 下的 `exp12_real_offline/20261222_145835_real_offline_verify/` 和 `exp13_refactor_regression/20261222_1510_exp13_validation/`。
- 按 [exp13 命令第 7 节](../../../launch/experiments/exp13_refactor_regression/COMMAND.md)核验七份清单，exp11 两轮 22/43、exp12 两轮 27/27、旧探针 3/2、exp13 40 项均匹配。exp11 第二轮与 exp12 首轮用各自快照。清单仅覆盖所列文件。exp12 旧命令最后一项应改用 exp11 第二轮快照验证。
- 本轮纯离线。七组相关测试共 35 项、静态 USD 两组 11 项全过。未启 Isaac、GPU 前向、训练或实机。13B CPU、13D 静态 USD、13E v3 的 JSON 与原件逐字节一致。13C 仅输出路径不同。13F 分支结果按解析后的 JSON 相等。另做下列独立反例及原始数据复算。

## 独立检查与反例

### exp12　原反例已拦截，仍需校验量测请求

按[验证命令](../../../launch/experiments/exp12_real_offline/COMMAND.md)在新目录复跑 A/B/C。另用旧探针等价输入复测，关节跳变和布尔配置分开测，避免前置拒收遮蔽后续检查。核查[验收](../../../mobile_manipulator/perception/real_capture_audit.py)、[入口](../../../mobile_manipulator/perception/real_offline_intake.py)、[量测](../../../mobile_manipulator/perception/camera_metrology.py)与[机械臂核对](../../../mobile_manipulator/kinematics/arm_feedback_check.py)。

- 两组各 50 帧旧录像按历史来源退出 0，冒报新采集退出 2。直接读取首帧深度和内参，反投影后由协方差最小特征值开方，五块 ROI 的平面 RMSE 为 1.6577、1.3793、0.8693、0.5843、0.4381 mm。端点邻域中值复算三条弦长 171.8128、33.6294、41.4446 mm。蓝块右端已由 368 内缩至 362，测量对象随之变化。
- 合成 61 ms 偏斜、会话中间帧 q1 增加 0.35 rad 并重算控制器位姿均退出 2，阻断下游。160.058 mm 失配退出 3。100 mm 基座偏移下，布尔 false 报超差，字符串 `"false"` 报配置非法，均退出 3。共线 ROI 被拒。混深端点保留 400.1889 mm 原始值且标为有歧义，单像素对照为 9.8361 mm。
- **新反例**　退化 ROI 单独退出 3，追加合法异名 ROI 仍退出 3，改为同名则退出 0。字典覆盖了先前失败项。提供合法平面并把 100 mm 参照两端均设为 (12,8)，返回 0 mm、`ok`、退出 0。显式传空配置 `{}` 返回未请求和退出 0。只传线段无 ROI 会抛未捕获的 ValueError。需区分请求无效、量测可用和尺度容差。
- 暂限人工辅助诊断。来源为外部声明，粗略换姿阈值未经标定。无新格式带臂实拍、外部尺寸真值、手眼及实测停稳误差，退出 0 不能替代现场精度判断。

### 13A　历史分母成立，排除全部影响的证据不足

旧探针 4 个错配均被拒，3 正例保留。独立按 AST 查 exp06–11 共 81 个 Python 脚本，13 个直接命中关注调用（6、3、1、0、0、3），其余 68 个未查到直接调用。它们不等于运行次数。三份 exp06 缓存各 20 个唯一案例与视角数组合，站位与元数据最大差 0，60 条均缺视角顺序。exp11 首轮五组阶段匹配、固定规划和第二轮 CPU 配对标志均通过。

[历史审计脚本](../../../launch/experiments/exp13_refactor_regression/run_13a_history_audit.py)按符号和字面量 `max_views > 2` 判脚本，没有实际分配“记录不足”的分支。批次判定没有汇总存档异常，首轮存档状态及无需勘误结论写死。未发现四类缺陷已改变历史表格，逐次运行和旧缓存顺序仍未知。

**新反例**　C02 观测为正序，临时缓存改为倒序会报错，同时把 `params.expected_views` 写成倒序后返回 150 条，观测来源仍显示正序。[公共入口](../../../mobile_manipulator/modules/pipeline.py)只对未传入该参数的情况填入真实顺序，[缓存加载器](../../../mobile_manipulator/grasping/generators/cached.py)只与传入期望比较。

### 13B–C　前筛和指定规划必须分别计数

复跑 [13B CPU](../../../launch/experiments/exp13_refactor_regression/run_13b_cpu_combos_and_isolation.py)，另从公共入口取拒绝原因。以下为双视回放，不启用 RM4D。

| 案例与方法 | 生成 / 进入规划 / 可行 | 常规流程 | 指定候选另测 |
|---|---:|---|---|
| C02 偏心解析 | 38 / 16 / 8 | 首解 off_0130 | 自研和 cuRobo 均通过 |
| C08 缓存 EdgeGrasp | 150 / 32 / 1 | 首解 edgegrasp_std_0002 | 两者均翻转通过 |
| C08 解析 | 2 / 0 / 0 | 2 条均超过夹宽上限 | ctr_0001 直送自研报 L2 |
| C10 解析 | 18 / 0 / 0 | 18 条均有闭合邻物冲突 | off_0044 两者均拒于 L4，自研报 −20.069 mm，cuRobo 报进近求解失败 |

固定规划复用相同抓姿、起点与环境。自研按首尾相接的路点统计，且从限位统计排除 transit 起点。cuRobo 使用稠密段，展开段舒适区最大超出 0.3316 rad。零边界跳变不证明轨迹逐点等价。移除 offline_gt 文件后的三案测试预算 8，仅说明未探测到打开该类路径。核过 [GPU 调用与比较](../../../launch/experiments/exp13_refactor_regression/run_13b_gpu_networks_and_curobo.py)和逐项存档，EdgeGrasp 50、GraspGen-X 64 条的 ID、顺序、旧中心和旧分数与 Stage 0 对齐。后者最大分差 3.31×10⁻⁶。新旧轴向仅存差值，无法由该文件重算全部原向量，未独立重跑 GPU。

**C06 的关键反例**　[13C 脚本](../../../launch/experiments/exp13_refactor_regression/run_13c_multibase_and_store.py)取四视融合后首个适配成功候选，复用同一世界抓姿、持物代理及规范起点，直接调规划器。独立固定翻转后，ctr_0001 仅 v1（y 约 +140 mm）通过，退出规划净空 13.302 mm，关节余量 27.557°，其余三个站位 L2 未命中。不翻转时四站全未命中。但它宽 80.833 mm，超过规划上限 80 mm，单独补查还有夹指提前碰目标点云，两种翻转均未获准。该条只证明后端对站位敏感。直接调用和 [full_plan 指定索引](../../../mobile_manipulator/modules/pipeline.py)都不能代替[四阶段前筛](../../../mobile_manipulator/grasping/interface.py)。

独立重算两个场景各 1–4 视前缀，C06 每次 2 条全部超宽，C10 每次 18 条全部闭合冲突。当前组合无法据此比较换位与原位计算的收益。未知率下降可复算，反序时 C06 网格锚点变化 13.779 mm。“误标空闲为零”仅查 FREE 与 free_hits 的内部一致性，4 mm 体素无交集也不能独立验证语义分割。

[候选库](../../../mobile_manipulator/grasping/candidate_store.py)现有碰撞和往返测试通过。另用合成标签验证同 ID、相同中心双轴、宽度和 TCP 时，离线探针可被替换为普通候选，预开口改为 84 mm、禁止翻转后原翻转的 physx_pass 仍关联，默认排除离线探针的查询仍返回该条。该反例未写入历史库，尚无证据说明旧执行标签已串用。

### 13D　保留公共执行器取出证据，严格接触结论未知

1. 三个目录分别为初版（仅初始空报告，停止原因未知）、v2（桌面采图后调用不存在的 `EntityRoleResolver.role` 抛异常）、v3（双场景和一次货架抓取有记录）。仅 v3 有完整抓取记录。不能宣称整批仅一次启动，也没证据表明前两次为抓取失败或保护中止。不能用 1/3 或 1/1 估计自主成功率。
2. [冒烟脚本](../../../launch/experiments/exp13_refactor_regression/run_13d_isaac_smoke.py)第 241–328 行使用 OracleSegmenter、理想底盘位姿和已知固定结构，未把动态真值形状装入在线验证器。双视后第 284 行再次[复位](../../../mobile_manipulator/sim/runtime.py)，重置底盘、关节、物体及接触状态，沿用之前融合结果。第 455 行确实将首解传给[公共执行器](../../../mobile_manipulator/tasks/grasp_executor_6dof.py)。可计复位后连续抓取，观察到执行的连续性未验。
3. C02 仅激活目标，38 生成、16 送规、9 可行。执行器报抽出末/保持末净空 +40.4/+41.0 mm，保持 2 s。复算 395 条遥测，最后 41 点跨度 2.00 s，最小抬升 124.56 mm、最小出界余量 41.0 mm，整段采样保护状态 NORMAL。抽出末依赖执行器汇总，遥测缺阶段及原始物体姿态，不能独立重建逐步包络。无活动邻物，不能据零漂移评估抗扰。
4. **撤回零意外接触推断。** [接触快照](../../../mobile_manipulator/scene/contact_observation.py)写入 pair、category、policy，脚本第 425–429 行读取不存在的 classification，把缺省空串视为允许。目标计数按 Obj_box 子串匹配，含支撑接触，2365 步不能当成夹持时长。[安全策略](../../../mobile_manipulator/scene/contact_policy.py)下机器人碰物体也可不触发共享停止。合成臂身碰盒复现漏报。20 Hz 仅存活跃对数量，缺逐步接触对、瞬态事件和受力，无法从该包找回严格标签。现有证据也不能反推确实碰撞。

### 13E–F　数值可复现，信息来源限定解释

- [13E](../../../launch/experiments/exp13_refactor_regression/run_13e_offline_control_and_held_audit.py)三版为同一数据再分析。初版第 75 步误指超限，v2 改用瞬时 cmd 后为 119，v3 加入后验检测器 D。原始 A 1885 帧与 FF 120 帧的共同命令一致，实测最大轴差首次超过 0.005 rad 在 86 步，跟踪误差超过 0.04/0.08 rad 在 101/119 步，末值 0.080320 rad。D 在 99 步报警，正常前缀 1549 帧零误报。C 的 288 是报警帧，合并为 18 段。A/B/C/D 均看过该数据，未验证跨轨迹保护。沿用[第七批中止](../../experiments/platform/exp10_batch7/20261222_1023_7ab.md)。
- 用 held.csv 定阶段，取闭合末、微抬末的物体角点分别变换到法兰系，再沿实测法兰轨迹传播。self #34、cu #34、#48 的抽出段分别 567、500、654 步，最大角点误差分别从 86.433、82.908、1.904 降至 0.445、0.317、0.259 mm。#34 闭合末模型最小净空 36.97/36.85 mm，实际 8.83/12.87 mm。更新用了微抬末物体真值及后续实测法兰运动，仅为相对姿态误差的离线上限实验。
- [13F](../../../launch/experiments/exp13_refactor_regression/run_13f_branch_warmstart_and_cwd.py)的 102 个已知解逐值来自 128 个生成 FK 查询的原 q。B6 的 full 各预算均有 804 个请求端点，组成 402 个抓姿与翻转组合。其中 32 个已知端点来自[历史 cuRobo 成功规划](../../../launch/experiments/exp09_batch6/known.py)的 P/G 末点，31 个通过，F1_48/1/P 淘汰。full 单初值从 25 端点、12 个可连通翻转增到 31、15，新增 C06_2v/1、C07_2v/0、C08_2v/1。4/8/32 均为 39、19。这里对已有解与新结果取并集，没有向优化器注入新初值，未计取得旧解的成本。P→G 为同翻转关节插值、实际预开口、排除目标代理、外部净空 3 mm 的 OBB 检查。注释的 1.5 rad 限制未执行，抽核 full 首对最大约 0.3194 rad。未评完整取出。
- 仓外 CLI 只核存档。8 项的进程返回符合预期，但绝对配置只比候选 ID 和数量、规划可行数，缺失文件是缓存，未测真实网络缺权重。现场入口检查读错 metrology 键，记录为 null。exp13 多个脚本直接 write_text，旧命令所述自动防覆盖不可依赖。

## 结论和未决项

优先执行[下一轮离线任务书](../../handoffs/2026-12/20261222_1653_gemini_offline_evidence_fixes.md)。供规划窗口讨论的两点是先确认有通过进指、闭合检查的候选再研究换位价值，以及把微抬后的持物相对姿态变化纳入退出判断。现有样本未测无效往返、抓取条件退化发生率、任务耗时长尾与跨布局成功率，尚不足以决定学习路线或论文创新。

### 本机复核入口

复核产物由 Git 忽略。相对 `generated/experiments/` 的目录如下。使用本机原数据，在仓库根执行 `PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -B <目录>/<脚本>`。探针仅输出到终端。复跑实验原脚本须另指定新目录。

- `exp12_real_offline/20261222_164830_codex_review_hF5uof/` 中 probes.py 与 probes_final.txt 为最终结果，retest/ 为验证器复跑。早期输出在适配新字段和补充 ROI 前中断。
- `exp13_refactor_regression/20261222_164830_codex_review_ALz2TD/` 中 inputs.py、multibase.py、gates.py、audit.py 分别对应 inputs_final.txt、multibase.txt、gates.txt、verified.txt。另有 tests.txt、usdtests.txt、cpu.json、mb/、usd.json、control.json、branches.json。分支复算仅调 audit_warmstart_branch_coverage()。以两目录各自的 review.sha256 为准。
