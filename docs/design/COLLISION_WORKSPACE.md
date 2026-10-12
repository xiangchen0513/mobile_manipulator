# Collision 与桌边工作空间基线（C3.5 / C3.6 / C3.7 / C3.10.1）

## Safety-2A：实体角色与 Contact Policy（当前实现）

`scene/contact_policy.py` 集中定义 `EntityRoleResolver` 与 `ContactPolicy`，是 Shared Safety、Base 接触约束和独立 Teleop fallback 的判定来源。角色来自场景配置 `TabletopSceneCfg.entity_roles` 和显式实体 prim root 声明，不根据名称颜色、Static/Dynamic 或坐标推断。后续货架、固定隔板应显式声明 Fixture；普通物品声明 Object。未注册路径为 Unknown；路径匹配使用 prim 层级边界，不能把 `TargetCopy` 当作 `Target`。

数据路径：PhysX report → ContactObservation（collider path、category、contact points）→ ColliderIdentity（entity root、role、robot group）→ ContactPolicy（shared_stop、base_filter、reason、task_event）→ Shared Safety / Task Event。GUI 将同一个 policy 实例传给观察器和 ContactSafety。

| 接触关系 | Runtime Safety |
| --- | --- |
| Arm / Gripper ↔ Fixture | STOP + CONTACT_HOLD；保留已有 Base 接触响应 |
| Base ↔ Fixture | 原 Base 法向过滤、首次停止和退离 |
| Robot ↔ Object | 保留真实碰撞；不触发 Shared Safety 或 Base 接触锁存 |
| Object ↔ Object / Fixture | 不触发机器人安全停止，保留任务接触事件 |
| 明确 wheel collider ↔ Ground | 正常支撑 |
| 非支撑 Robot ↔ Ground / Robot ↔ Unknown | Arm/Gripper 共享停止；保留 Base 接触过滤 |
| Robot ↔ Robot | 通用自碰撞仍 Deferred |

四种 preset `tabletop40`、`occlusion40`、`tabletop40_wide`、`occlusion40_wide` 共用配置声明：Table 子树（含桌腿）为 Fixture，Target 为 Object，有 Occluder 时也为 Object。蓝块仍为 static collider，不能因为 Safety 允许接触就穿透它。Robot 和 Ground 使用独立默认 root 声明。empty 不预注册不存在的场景物品。

旧 `arm_occluder`、`ROBOT_TARGET_OTHER`、`TASK_FINGER_TARGET` 等 category 继续描述实际接触，不再直接决定危险与合法任务行为。`active_contact_details` / `recent_events` 保留全部实际信息及 policy 结果；`active_details` 只供 Base 使用需要约束的接触，因此 Robot-Object 不进入 Base latch。Base 的法向投影、参数、接触前减速及 Foundation 物理未改。

角色策略的 `manipulator_contact_starts` 只计危险 Arm/Gripper starts，用于捕获同一步 FOUND/LOST 和有界 history 耗尽；每个 pair 独立判定，允许 Object 不能遮蔽同时发生的 Fixture 接触。缺失 collider identity 的 Shared Safety 输入保守停止。`policy_contact_starts` 与 `task_event` 为后续 Task Evaluation 留边界；接触被允许不代表抓取成功，不实现扰动阈值或 reward。

CUDA adapter 沿用 PhysX tensor 接触采样，使用完整 rigid-body path 解析身份，并为普通动态场景物品提供 sensor；固定合并体和 wheel support 的既有解析策略保留。外部 rigid body 的 collider 必须属于同一实体角色，否则在创建 tensor view 前保守拒绝，不挑一个 Object 代表混合身份。Robot/Ground 子树不能改声明为其他角色。多 collider body 的代表路径不能提供逐形状的精细身份，通用自碰撞不在本轮验证范围内。

### Safety-2A 定向验收

证据：`generated/evidence/safety_2a_collision_roles/20261012_152107_645453/`。18 项角色/接触策略定向测试与选取的 14 项 Safety-1 兼容测试通过，共 32 个不同用例、34 次测试执行。首次两个测试构造错误及仅重测这两项的记录保留；没有重跑全部旧测试。收尾新增声明与 tensor 身份入口校验，用新的定向测试验证（含实际 constructor 的 fake-view 测试）；复用此前相同单实体物理路径的 PASS，不追加仿真。

CUDA `cuda:1` 与 CPU 在 occlusion40 各执行一次：真实静态蓝块接触保持 NORMAL / 无 Base latch，真实桌面接触进入 CONTACT_HOLD / 取消轨迹 / 固定 Hold / Runtime 拒绝 / 任务失败传播；混合 Object+Fixture 和未知实体使用明确标记的事件注入验证，两端判定一致。另在 CUDA tabletop40 执行一次真实抓取/抬升/保持，成功且共享状态 NORMAL。三次诊断段分别约 85.6、39.9、40.6 s（不含 App 启动与退出），每个进程外层上限 180 s，均正常退出；宿主退出与 kernel 检查证据保留。

实体 GUI 键盘、Camera Mission02/03、Base chassis 与 Object 的真实接触、未来货架物理场景和混合角色 rigid body 的实际 CUDA 场景为 NOT RUN。通用自碰撞、受检人工退离和 Hold 漂移根因不在本轮解决。原 Safety-1 `check_safety_1.py` 的 Occluder-STOP 用例保留为旧规则诊断，不能作为当前角色策略验收；其历史 evidence 不覆盖。

## Safety-1：共享 Arm / Gripper 执行机制（Safety-2A 沿用）

`control/contact_safety.py::ContactSafety` 是 GUI 主线程的共享安全状态。`ArmTargetState.reset/move` 与 `GripperTarget.set_target` 接受普通命令前检查它；GUI 最终 Arm position target 和 Gripper driver target 再经过同一状态。初始化和 whole-scene Reset 是显式状态恢复入口，不属于正常运动命令。Teleop 的 `active` 和局部 IK latch 不再决定全局危险接触保护是否生效。

每个 PhysX step、robot update、ContactObservation 更新后执行共享 safety update。角色策略判定的 Arm/Gripper 危险接触，即使没有 Cartesian jog 或处于 Runtime/Mission MOVING，也取消整个旧 Arm trajectory，并仅在首次停止时采样一次 actual q 和 gripper driver q，写入固定 Hold target。期望关节速度 target 写零，不把实际 qd 直接清零或 teleport。持续接触、重复 stop 与连续 Num5 不重新采样 Hold。一次停止冻结 Arm 和 Gripper；任务立即以 `COLLISION_FAILURE` 退出，不继续 grasp/lift，不将停止当作到达或普通 timeout。Base 继续使用原独立 normal filter/retreat，参数未改。

状态：`NORMAL → CONTACT_HOLD → RECOVERY_PENDING`。Num5 在危险接触仍存在时只申请恢复；不解除共享 latch，也不执行退离。在所有危险接触连续消失至少 0.5 s、每次采样间隔不超过 0.05 s 后，必须再次显式按 Num5 才解锁；没有自动恢复。瞬时 LOST、丢采样和一个 pair 的消失不能解锁。NORMAL 下 Num5 取消正在插值的目标并保持最后 accepted q，重复操作不会将物理漂移重新定义成新 target。Whole-scene Reset 清 contact cache、安全状态、旧输入、Runtime queue，并增加 reset generation。Safety-1 不保证接触未报告时物理上完全分离；有疑问时使用 whole-scene Reset，受检接触退离留给 Safety-2。

CPU callback 与 GPU tensor adapter 均进入 ContactObservation 的相同 snapshot。观察器保留全部 active pair details 和 128 条有序 recent reports；角色策略危险 starts counter 避免同一步 FOUND/LOST 或 history 耗尽时漏停。旧 named contact flags 保留观察语义，`unsafe_collision_any` 使用 policy 结果。

Safety-2A 下所有 Robot-Object 接触不因接触本身共享停止；finger 与目标的类别仅供任务判断。未知外部 Arm/Gripper 接触和非 support ground contact 保守停止。未开启 general self-collision；`SELF_CONTACT_DEFERRED` 不能被解释为经过安全验证。

Runtime 保留原 Common Actions 和命令字段；回复的 accepted 仍只表示 queued，增加 command_id/execution_status/generation。锁存时 Arm/Home/Gripper 请求直接 rejected；进入停止或 Reset 时旧 queue 作废，主线程再次校验 generation/epoch，避免已 drain 的旧命令重新作用。`{"type":"safety_status"}` 返回纯数据 safety snapshot 和有界 command results；取消、拒绝与 command_complete 不代表 actual target reached。

保护入口：Keyboard XYZ/RPY、Runtime Arm/Home/Observation、Camera observation、Mission01/02/03 的实际 Arm movement、GroundTruthGrasp、Gripper manual/runtime/mission。任务使用 `tasks/safety.py::task_step` 在执行前后检查，防止 HOLD 被当作正常完成。未来 Policy 必须使用已有受保护 target 接口与共享 GUI 执行 gate；直接调用裸 Articulation 写入不构成已支持的安全入口。

可用 `python launch/control/send_runtime_command.py safety-status` 读取安全状态和最近执行结果。NORMAL 下 Num5 和 whole-scene Reset 使旧 operation ticket 失效，任务输出 `OPERATION_CANCELLED`；真实危险接触输出 `COLLISION_FAILURE`，两者不会混为同一碰撞事件。

低开销 Hold trace 仅在 Safety-1 诊断启用：sim time、actual q、accepted q_cmd、PhysX actuator target、qd、EE pose、active contacts、safety state、Hold 更新次数。目标固定与物理漂移分别报告；物理漂移根因未经诊断不得归因重力。验收证据位于 `generated/evidence/safety_1_unified_stop/<run_id>/`，本节描述实现，不替代实际 regression result。

尚未实现：受检人工退离、多接触点 FK/Jacobian、自动脱困、完整运动前碰撞规划、RL termination。反馈式 stop 无法撤销首次接触已经发生的 physics step。Safety-2 才处理退离、Num5 体验、Hold 遗留物理问题，以及默认关闭 Base pre-contact slowdown；本轮没有修改该默认。

### Safety-1 历史自动回归记录（保留当时规则）

证据目录：`generated/evidence/safety_1_unified_stop/20261012_123054_873213/`。23 项无仿真单元测试通过；CPU/CUDA headless 真实 Table/Occluder 接触、固定 Hold、Runtime 拒绝和共享任务 collision failure 通过。CPU 定向补测绝对 q、Gripper、外部 CLI 拒绝及既有 Base 退离后显式确认解锁通过。Mission01/02 各执行一次通过；Mission03 诊断路径修正后通过（首次失败保留）。CPU/CUDA 有效接触结果复用本目录 `*_before_final_checks.json`，额外 CPU 诊断采样失败另行保留；没有把失败日志改写为成功。

每个 CPU/CUDA Hold trace 有 121 个采样，accepted q_cmd 与 actuator target 变化均为零、Hold 更新一次。actual q 与 target 最大误差约 0.00542 rad，约 1.04 s 窗口的 arm-base FK 末端 Z 变化分别为 −3.369/−3.360 mm；最后 30 个采样 Z 峰峰值约 0.00889/0.00427 mm。目标恒定不能证明物理漂移已消除，根因仍 UNVERIFIED。未修改重力、质量、刚度或 solver。

本轮实际机器为双 RTX3090、约 32GB RAM，CPU 用于 Camera Mission；CUDA 测试无 Camera、无 GUI。实体 GUI 键盘和 RTX2060 Laptop CUDA GUI+Camera 为 NOT RUN；程序调用键盘 handler 的通过不冒充人工键盘验收。最终结果与每次运行耗时以该目录 `summary.json`、`test_execution_summary.json` 为准。

## 范围与结论

当前 C3.7 safety profiles、wide preset 与独立碰撞信号见本文 C3.7 节。以下 C3.5/C3.6 数值与 evidence 保留当时语义。

C3.10.1 的 CPU/CUDA 法向、切向和零指令对照见本文最后的 Contact Semantics Audit。历史 C3.10 `3.91165 mm > 3 mm` FAIL 保留，不以扩大阈值消除。

**C3.5 = PASS；COLLISION OBSERVABILITY = PASS；PHYSICAL HARD-CONTACT RESPONSE = DEFERRED。**

C3.5 审计实际 collider，建立外部接触分类、只读几何净空与小范围桌边采样。机器人资产、Common Action、C2 抓取、场景几何、接触参数、Camera、灯光与 renderer 均保持原基线。旧 base-table guard 保留。

几何检查采用实际 collider 的保守 OBB：正的 SAT separation 是欧氏净空下界；OBB overlap 只代表潜在碰撞，不能直接等同于真实 mesh 穿透。工作空间结果仅针对静态观察姿态，不保证到达路径、抓取 IK、完整自碰撞或动态制动安全。

## Collision geometry audit

USD 来源：`assets/mobile_manipulator_v02_collisionfix.usd`。同时读取已有 `generated/mobile_manipulator_v02_isaac.urdf`，并用实际 PhysX body poses 验证 FK；13 个 body 的最大位置误差约 0.45 μm、旋转误差约 0.000024°。

| 部件 | 实际 collider | PhysX 与安全用途 |
|---|---|---|
| chassis | root 下一个 Cube，0.468 × 0.416 × 0.126 m | 已启用、scene query 命中；用于底盘净空 |
| 四个 wheel | 四个 Cylinder，半径 0.0753 m、宽 0.042 m | 已启用、scene query 命中，实际 wheel–ground 接触成立 |
| root 固定合并部分 | `/World/Robot/base_footprint/collisions`，两个 mesh 合并为 convexHull | 已启用，包含固定安装部分；参与 base-table 判断 |
| xarm_link1…6 | 每个 link 一个 convexHull merge collider | 已启用；link6 合并三个 mesh，含 wrist、gripper base、camera mount |
| gripper 活动部分 | 左右 outer/inner knuckle 与 finger，共六个 convexHull collider | 已启用；fingers 的真实 target 接触独立于危险碰撞 |
| ground | `/World/Ground/collisionPlane`，Plane | 已启用；ground visual Mesh collider 关闭 |
| table | top 与四条腿，各一个静态 Cube | 已启用；分别进入净空检查 |
| target | 0.05 m Cube，动态 rigid body，0.1 kg | 已启用，正常落桌、夹持、抬升 |
| occluder | 静态 Cube，0.045 × 0.08 × 0.12 m | 已启用；仅 occlusion40 存在 |

完整 prim path、局部 bounds、merge mesh 成员、URDF collision 类型与 PhysX query 命中保存在各次 `summary.json`。原始 USD 的 contact/rest offset `-Inf` 表示 PhysX 自动默认值，报告以字符串注明；本轮未设置或推测 cooked offset 数值。

root 合并 collider 的局部 bounds：x=[-0.04131, 0.307165]、y=±0.063、z=[0.122, 0.276800] m。包含 wheels 的底盘保守占地约 x=±0.261664、y=±0.260 m，并保留 root 安装件向前到 x=0.307165 m 的凸出。

桌面 bounds：x=[0.90,1.50]、y=[-0.40,0.40]、z=[0.36,0.40] m；桌腿中心 x=0.96/1.44、y=±0.34 m，尺寸 0.04 × 0.04 × 0.36 m。底盘低于桌面，不应把整张桌的 x-y 投影当作完全禁区；但机械臂仍必须单独检查。

## Contact 分类与观测

允许的 TASK CONTACT：

- `TASK_FINGER_TARGET`：finger ↔ target。
- `TASK_TARGET_TABLE`：target ↔ table。
- `TASK_SUPPORT_GROUND`：明确列出的四个 wheel collider ↔ ground。

危险外部接触：`base_table`、`arm_table`、`gripper_table`、`arm_occluder`、`gripper_occluder`；另外记录 `base_occluder` 和非支撑部件的 `robot_ground`。其他 robot–target 接触单独记录为 `ROBOT_TARGET_OTHER`，不冒充正常 finger 接触。robot–robot 接触归为 `SELF_CONTACT_DEFERRED`。

`contact_observation.py` 在 PhysX 初始化之前给 rigid bodies 加 report API（threshold=0），订阅 PhysX contact report。输出 collider pair、分类、FOUND/PERSIST、contact point 数量、active pairs、累计 event count 和 latched 危险标志 `collision_any`。C3.5 起初不读取力、冲量或 contact point 坐标；C3.6 增加 position、normal、separation 数据，仍不依赖力阈值。

必须在 `sim.reset()` 前启用 report API；初始化后补加曾遗漏 target–table 事件，已修正。C3.5 的新观测仅由诊断入口 opt-in；C3.6 已在两个有桌面 preset 的正常 GUI 启用报告与 base command 过滤。初始化顺序保持不变。

分类粒度受 fixed merge 限制：link6 的 gripper housing/camera mount 接触整体记为 `arm_*`；不能把同一合并 collider 的事件精确归属某个外壳。

## 旧 base-table guard

实现仍为 `scene/base_table_safety.py`：桌前沿 x=0.90 m，margin=0.12 m，允许的 robot front x=0.78 m，预测时间 0.15 s。使用整个机器人 visual-inclusive body bounds，预测正向世界 vx 与 yaw 扫掠；保留 lateral/retreat。

结论：**GUARD_CONSERVATIVE**。663 个样本中，250 个满足本轮 SAFE 条件，其中 192 个仍被旧 guard 禁止以 body vx=0.08 m/s 前进；295 个 base-only 无潜在桌碰撞样本也被禁止。

例：base=(0.40,-0.20) m、yaw=-45°，底盘净空下界 205.0 mm，观察姿态 arm/gripper 净空下界 221.5 mm；旧 visual envelope front x=0.8141 m，超过 0.78 m，因此仍触发 guard。

C3.5 未放宽 guard。C3.6 的正常人工驾驶已退出该固定阈值，旧实现仅作 debug/历史回归与局部 C2 staging 停点。离线 SAFE 并不证明运动路径及后续抓取可行，首次 contact 停止测试也不证明持续硬接触响应稳定。

## Geometry-aware clearance

`collision_geometry.py` 从 CollisionAPI、mesh-merge collection 与 primitive 参数提取局部 collider bounds，结合实际 runtime pose 或验证过的 URDF FK，使用 15-axis 三维 OBB SAT 分别检查 base/arm/gripper 与 tabletop/legs/occluder。

该判断随 base x/y/yaw 变化，考虑高度与每条腿，避免单一固定 x 阈值。Cylinder 用外接 32 边形的 bounds 保守包含圆柱。正 separation 可证实无 shape overlap；零/负值进入保守排除区域，不能报告为确认的物理 penetration。PhysX contact offset 可能使真实 contact report 早于几何表面相交，因此未来在线控制还需要正 margin。

## 关键姿态与关节限位

运行时读取每轴 actual q、lower/upper limit、最近限位距离，同时输出 rad 与 deg。完整数值保存在 Mission 01/02 的 `summary.json`；没有使用截图推断碰撞或限位。

以下为 Mission 02 实际运行值；home 在出生点，observation 在桌前，后续阶段使用各自实际 root pose（并非假定 base 固定）。

| 姿态 | base x (m) | arm–table 下界 (mm) | gripper–table 下界 (mm) | 危险 table contact |
|---|---:|---:|---:|---|
| home | 0.0026 | 646.6 | 711.1 | 无 |
| observation | 0.3983 | 221.3 | 160.7 | 无 |
| pregrasp | 0.3802 | 152.7 | 95.1 | 无 |
| grasp | 0.3727 | 84.9 | 13.7 | 无 |
| lift/hold | 0.3547 | 193.8 | 121.3 | 无 |

六轴最近 limit margin（rad / deg）：

| 姿态 | joint1 | joint2 | joint3 | joint4 | joint5 | joint6 |
|---|---|---|---|---|---|---|
| observation | 6.2134 / 356.00° | 0.4177 / 23.93° | 0.2355 / 13.50° | 6.2754 / 359.55° | 2.2910 / 131.26° | 6.2425 / 357.67° |
| pregrasp | 6.2728 / 359.40° | 1.6635 / 95.31° | 1.7590 / 100.78° | 6.2760 / 359.59° | 1.3731 / 78.67° | 6.2483 / 358.00° |
| grasp | 6.2738 / 359.46° | 1.7629 / 101.01° | 2.0113 / 115.24° | 6.2759 / 359.58° | 1.6295 / 93.36° | 6.2467 / 357.91° |
| lift/hold | 6.2715 / 359.33° | 1.3874 / 79.49° | 1.1637 / 66.68° | 6.2750 / 359.53° | 1.0568 / 60.55° | 6.2502 / 358.11° |

observation 最受限的是 joint3，余量约 13.50°；lift/hold 最受限的是 joint5，余量约 60.55°。当前 lift/hold 未接近 table 或 joint limit。未检查完整 arm self-collision，不能据此声明任意 arm–arm 接触安全。

Mission 01 的 home/pregrasp/grasp/lift 同样无危险 table contact；抓取位 arm/gripper 净空下界分别约 85.7/15.0 mm，lift/hold 为 195.8/124.1 mm。诊断保存了 move_pregrasp 和 adjusted_pregrasp 两个实际姿态，表中 pregrasp 使用后者。

完整 q、lower/upper、nearest margin（rad/deg），全部 runtime body poses、逐类 clearance 和 active contact pair 见 Mission 01/02 证据。两次正常抓取分别记录 1821/915 个 finger–target report headers（含 PERSIST，不能等同于独立接触次数），危险事件均为零；最终 hold 中左右 finger–target pair 仍实际存在。

## 第一版桌边 workspace

只读离线采样，不向 PhysX 写入采样 pose：

- x=0.30…1.10 m，步长 0.05 m。
- y=-0.60…0.60 m，步长 0.10 m。
- yaw=-45°、0°、45°，共 663 个样本。
- 使用 real_intrinsics 推荐 observation q；验证 joint limits 和 base/arm/gripper–table bounds。
- 暂定 task region：target 在 body 前方，平面距离 ≤1.1 m，横向偏移 ≤0.6 m。这只是当前诊断的粗范围，未声明为 reachability。

| 分类 | 数量 | 定义 |
|---|---:|---|
| SAFE | 250 | joint valid、base/observation 无 OBB overlap、净空下界 ≥20 mm，且位于暂定 task region |
| CONSTRAINED | 89 | 无 OBB overlap，但 margin 不足或暂定 task region 不满足 |
| COLLISION / INVALID | 324 | OBB 潜在 overlap 或 joint invalid；不等于 324 次实际接触 |

证据：`generated/evidence/table_edge_workspace/20260930_185257_121656/`，包括 `audit.json`、`summary.json`、`workspace_samples.csv`、`workspace_xy.png`。后续 C4 可据此筛选候选区域，仍须验证路径与实际抓取。

## 低风险 contact test 与限制

两次重复测试采用同一现有 base 固定合并 collider 与前侧桌腿，先以 FK 确认一次性 root setup 处全机器人净空下界约 34.835 mm，然后以 5 mm/s 接近。旧 guard 只在这段有最大位移限制的诊断中暂时绕过，finally 恢复。

两次均约前进 32.49 mm、668 steps 后收到真实 CONTACT_FOUND；pair 为 `/World/Robot/base_footprint/collisions` ↔ `/World/Scene/Table/Leg_0_1/geometry/mesh`，各有两个 contact points。首次事件后在下一 physics step 前清零，再执行 24 个零命令 steps。最大测得平面速度约 5.003 mm/s，无 NaN、姿态异常或 PhysX crash。

**PHYSICAL HARD-CONTACT RESPONSE = DEFERRED**。这验证了首次事件检测与停止，未验证持续 root velocity 硬顶 static object，更未验证事故反弹。未来可复用报告做 termination 输入；本轮没有 reward 数值，持续硬接触不作为未来 RL 可用能力。

成功 contact 证据：`generated/evidence/table_edge_workspace/20260930_190553_627375/summary.json`。

保留两次早期失败证据：首次 audit 的 JSON 遇到 USD 默认 `-Inf` 序列化错误；首次 probe 的 yaw=180°/home 候选被离线 arm-table bounds 排除，尚未执行 root placement 或接触。两者均不是 PhysX 失稳；已分别修正报告编码与安全 setup 选择，未改 physics。

## 回归与阶段验收

诊断分别调用现有 Mission 01 / Mission 02 的同一任务入口，各执行一轮真实抓取，未复制 IK 或状态机；另调用现有 C3 检查并执行两次 reset。

| 回归 | 结果 | 证据 |
|---|---|---|
| Mission 01 / tabletop40 | PASS；双指接触、lift/hold/verify，cube bottom=0.50934 m，要求 ≥0.45 m；危险接触为零 | `generated/evidence/table_edge_workspace/20260930_191630_575322/summary.json` |
| Mission 02 / real_intrinsics + preview | PASS；同一 C2 task，cube bottom=0.50776 m，要求 ≥0.45 m；RGB/Depth、fresh frames、mount following 正常；危险接触为零 | `generated/evidence/table_edge_workspace/20260930_192509_483025/summary.json` |
| occlusion40 | PASS；遮挡约 52.97–53.14%、原 C2 corridor BLOCKED、两次 reset 正常；无 robot 外部危险接触 | `generated/evidence/table_edge_workspace/20260930_193028_108156/summary.json` |

Mission 02 原格式证据保存到 `generated/evidence/ground_truth_grasp_rgbd/20260930_192521_650769/`，包括 before/after RGB、metric Depth、Camera 与 grasp result；mount 最大位置/角度误差约 7.17e-8 m / 2.49e-5°。所有实际 GUI 运行保持单实例，并在下一次启动前确认宿主进程已经退出；最终实例也已退出。

occlusion40 还实际观察到 target–occluder 的 CONTACT_PERSIST，归为 `OTHER`，不归为 robot 危险碰撞。两物体 x 方向几何间隙约 2.5 mm，报告与 contact offset 的近距离接触机制相符，不能据此宣称 shape 穿透。没有修改目标、遮挡物或接触参数；未来任务需另行决定这类物体间接触的语义。

分类顺序对称性、正常 finger/target 与 support/ground 分类、危险 table/occluder 分类、三维 SAT 高度分离检查通过；Python 编译与 `git diff --check` 通过。

未做：general/full self-collision、manipulability、singularity metric、RL/reward、base reposition policy、viewpoint optimization、MoveIt/cuRobo、动态障碍物、pushing、高保真撞击物理、noise/randomization。runtime selfCollisionEnabled 仍为 false。


## C3.6 Runtime collision-safe base interaction

**C3.6 = PASS。** 首次真实 contact、停止压入、退离及 vx/vy/wz 四个用例通过；Mission 01/02 与 occlusion40 回归通过。持续硬接触响应仍 DEFERRED。

### 控制语义

正常 tabletop40 / occlusion40 人工驾驶默认使用 `RuntimeBaseSafety`：

```
用户 keyboard / localhost base velocity
  → nominal Common Action clamp
  → geometry 近距离限速 + 已发生 contact 的方向过滤
  → PlanarBaseController
  → physics step / runtime update
  → PhysX contact report
  → 首次危险 contact：下一 physics step 前立即写零 planar velocity
```

**FIRST CONTACT allowed；sustained HARD PUSH prohibited；retreat allowed。**

没有新的固定位置禁区。actual collider OBB 与 table/legs/occluder 净空下界小于 40 mm 时，限制保守 surface speed 至 20 mm/s（平移速度与 yaw×保守半径之和）。该逻辑限速、不在 contact 前停车。机器人上方 arm/gripper 首先碰桌时，同样会过滤底盘命令，因此桌面边缘测试没有假定一定是 chassis。

真实 contact 后，保留 outward planar normal 的退离分量，去掉平移 inward 分量；yaw 若在任一 contact point 增加压入则清零。多 contact 采用保守投影并最终验证，必要时清零平移。切向分量可以保留，因此“停止压入”不等于完全固定 root pose。normal 朝向用实际 collider center 与障碍物 center 确认；yaw 的速度计算使用实际 root COM。

contact LOST 后仍保留方向 latch，直到该 collider pair 的保守 SAT separation >5 mm，再 CLEAR，避免接触短暂消失后立即重新压入。反向退离在 latch 期间仍允许。reset 清除观察器与 safety latch。latch 是局部接触防抖，不是固定桌前 x 阈值。

### 旧 guard 与任务兼容

- C3.6 当时的 GUI 参数为 `--base-safety-mode contact`。C3.7 当前入口使用 `manual_safe`（默认）/ `task` / `legacy`，不再接受旧 `contact` 名称；历史 evidence 原样保留。
- `--base-safety-mode legacy`：显式 debug/旧行为。
- 历史 scene/base/C3.5 diagnostics 继续使用旧行为。
- Mission 01/02 的 `stage_base_at_table` 局部启用旧 guard，复现已验证的 C2 base staging 停点；finally 恢复正常 runtime。没有更改抓取几何、IK、target、actuator 或 physics。

旧 x=0.78 m robot-front 限制不再代表正式桌边工作空间。C3.6 的首次桌面接触 root x≈0.656 m，明显进入原 home/staging root x≈0.448 m 以后的区域。

### 用户控制与事件

现有 `launch/control/send_runtime_command.py` 最小增加 `base` / `stop`。base 为 body-frame `[vx,vy,wz]`，受原 Common Action limits 校验；现实时间 lease 默认 0.5 s、最长 5 s，到期停止。keyboard 运动接管，停止/焦点切换/reset 清除 remote lease；命令 accepted 仍只表示入队。

terminal 用事件形式打印 CONTACT START（分类/pair）、base penetrating command blocked、CONTACT END、CLEAR，不逐 physics frame 打印重复 contact。runtime 可读取：

- `demo.collision_state['active_flags']['base_table']` 等：当前实际 active contact。
- `demo.collision_state['base_table']` / `collision_any`：自上次 reset 累计 latched 历史标志。
- `active_pairs`、`contact_starts`、`contact_ends`、`event_counts`。
- `runtime_base_safety.events`：首次 contact pose、command、point/normal/separation；`last_runtime_safety`：请求/过滤后的 command。

未来 Task/RL 可读取这些事实。本轮没有 reward 数值、RL done 或 episode termination。

### 实际 GUI 验证

桌面边缘使用真实 Carb keyboard events（前进 I、退离 COMMA）；其余三例使用现有 localhost runtime command server，并实际执行 launch/control 子进程验证用户入口。各 setup 先正常 reset，再通过实际 base command 驾驶到测试起点；target 只按既有 reset 恢复原 pose。每例首次接触后继续发送接近命令 120 steps，验证过滤，再反向驾驶到 contact/latch 清除。

| 用例 | 首次 root x/y (m) | yaw (deg) | 实际 collider pair | 结果 |
|---|---|---:|---|---|
| table_top_edge_forward | 0.6561 / -0.0008 | -0.03 | `/World/Robot/xarm_link6/collisions` ↔ `/World/Scene/Table/Top/geometry/mesh` | contact / block / retreat PASS |
| front_leg_forward | 0.6309 / 0.3372 | -0.06 | `/World/Robot/base_footprint/collisions` ↔ `/World/Scene/Table/Leg_0_1/geometry/mesh` | contact / block / retreat PASS |
| front_leg_lateral | 0.9598 / 0.5715 | -0.10 | `/World/Robot/base_footprint/collisions/mesh_0/box` ↔ `/World/Scene/Table/Leg_0_1/geometry/mesh` | contact / block / retreat PASS |
| rear_leg_yaw | 1.2814 / 0.6595 | -10.33 | `/World/Robot/base_footprint/collisions/mesh_4/cylinder` ↔ `/World/Scene/Table/Leg_1_1/geometry/mesh` | contact / block / retreat PASS |

桌面边缘首先接触的是 link6 合并 convexHull，分类 `arm_table`；其细分 housing/camera mount 不能从一个合并 collider 的事件中精确区分。前向桌腿为 root 固定合并 collider，侧向桌腿为 chassis Cube，yaw 桌腿为 front-right wheel Cylinder，均分类 `base_table`。

四例全部在首次事件后、下一 physics step 前写零 planar velocity。持续接近阶段的最大平面位移分别约 2.858、1.153、0.838、0.838 mm（包含允许的切向运动与初始惯性残余）；报告的最大 penetration 均为 0 m，以 PhysX contact separation 的负值计算，不能等同于任意未报告表面的完整 penetration metric。最大 roll/pitch 约 0.00156° / 0.03203°，无 NaN、crash 或 PhysX explosion。无持续 root velocity 硬顶。

最终接触证据：`generated/evidence/runtime_collision_safety/20260930_210224_044440/summary.json` 与 `runtime.log`。第一轮完整接触验证仍保留在 `20260930_201405_750351/`。共 1 个桌面边缘用例、3 个桌腿用例；start/point 计数以 JSON 为准，PERSIST header 数不作为独立接触次数。

### Mission 与 scene 回归

| 回归 | 结果 | 证据 |
|---|---|---|
| Mission 01 | PASS；真实双指接触、lift/hold/verify，危险接触为零，局部 staging guard 已恢复 | `generated/evidence/runtime_collision_safety/20260930_202513_833610/summary.json` |
| Mission 02 | PASS；real_intrinsics + preview、RGB-D、双指接触、lift/hold/verify，危险接触为零 | `generated/evidence/runtime_collision_safety/20260930_203143_611712/summary.json` |
| occlusion40 | PASS；target/occluder/Camera 和两次 reset 正常，危险接触为零 | `generated/evidence/runtime_collision_safety/20260930_204320_724688/summary.json` |

Mission 02 原格式 RGB-D / grasp evidence：`generated/evidence/ground_truth_grasp_rgbd/20260930_203205_581606/`。最终限速实现的四个 GUI 接触用例另行复核通过；所有运行保持单实例，最终宿主进程也已确认退出。

整体验收索引：`generated/evidence/runtime_collision_safety/20260930_210224_044440/baseline_result.json`。Python 编译、单面/多面接触命令过滤、localhost 协议边界校验和 `git diff --check` 通过。

### 当前边界

本层处理 base command，不是 arm trajectory collision planner；保留 arm/gripper 外部接触观测，未建立任意 arm command 的自动安全控制。复杂多接触下 yaw 可以被保守阻断，仍可通过允许的平移退离。保守 OBB 不等于精确 mesh overlap。general self-collision 仍关闭；持续硬接触及高速撞击响应仍 DEFERRED。没有修改 solver、offset、mass、inertia、friction、restitution、actuator 或 timestep。

## C3.7：Safety profiles 与 wide task infrastructure

**C3.7 = PASS。** 三种 profile、wide geometry、部分遮挡、原 C2 corridor、workspace comparison 和旧 scene 回归通过；没有进入 C4 或 RL。最终索引：`generated/evidence/safety_profiles/20260930_231106_102389/baseline_result.json`。所有 GUI 验证串行执行，最终宿主检查无 Isaac Sim 实例。

### 三个正式 profile

CLI 共用 `--base-safety-mode`，`RuntimeBaseSafety(..., profile=...)` 可由代码显式选择；GUI 默认 `manual_safe`，未来自动 task 应显式选择 `task`。

| Profile | 接触前 | 真实接触后 |
| --- | --- | --- |
| `manual_safe` | 保守 collider 净空 <0.04 m 时，将 `norm(v_xy)+abs(wz)×radius` 限至 0.02 m/s | 首次 contact 立即零 planar velocity；过滤持续压入，允许 retreat / 合法切向分量 |
| `task` | 无距离限速，仅保留原全局 Base Action limits | 使用相同 contact report、方向过滤与退离逻辑 |
| `legacy` | 旧 fixed-front guard；保留历史近距离限速与接触兜底 | 同一接触报告与压入过滤；用于历史诊断/兼容 |

三者不改 Common Action：body-frame `[vx,vy,wz]`，m/s、m/s、rad/s；名义 limits 仍为 ±1.5、±2.0、±1.5。Profile 位于 `Demo.step()` 统一 base 执行路径，keyboard、localhost runtime command 与调用该 step 的代码都经过它。直接写 root velocity 或绕过执行路径调用 controller 不会自动获得这层保护。

Mission 01/02 的 C2 staging 继续局部启用 legacy guard 复现已验证停点，finally 恢复；没有改变 C2 几何或 IK。`task` 只取消接触前的距离限速，不取消 collision reporting / FIRST CONTACT / penetration filtering / retreat / finite-state 检查。本轮低速 contact test 不能证明全局最大 action 下的碰撞响应安全；高速撞击与持续 hard push 仍未验证。

### 可直接读取的 collision state

`ContactObservation.snapshot()` 与 `demo.collision_state` 增加：

- `unsafe_collision_any`：自 reset 起危险事件的累计 latch，等价于原 `collision_any`。
- `robot_table_slab`：robot ↔ `/World/Scene/Table/Top/*`；包括顶面、前/侧边及底面。
- `robot_table_leg`：robot ↔ `/World/Scene/Table/Leg_*`。
- `robot_occluder`：robot ↔ `/World/Scene/Occluder/*`。
- 更细的 `base_table_slab` / `arm_table_slab` / `gripper_table_slab`，以及对应 `_leg` 标志。
- 原 `base_table` / `arm_table` / `gripper_table` 与各 `_occluder`、`robot_ground` 保留。
- `active_flags` 提供上述信号的当前实际 active 状态；CONTACT END 后 active 清除，历史 latch 仅在 reset 清除。
- `active_pairs` / `active_details` 和事件中提供 `table_part=slab/leg`，原 category 与 PhysX body pair 保留。

允许的 finger–target、target–table、wheel–ground 不进入危险 aggregate。Root 固定合并部分（含 pedestal）按 base 分类；link6 合并的 housing/mount 仍按 arm 分类。TABLE LEG 是 safety/diagnostic concern，仍参与 runtime 接触过滤；不定义为第一章核心 learning objective。本轮没有 reward 数值、done、observation vector ordering、policy frequency 或 normalization。

### Wide geometry 与 workspace 边界

`tabletop40_wide` / `occlusion40_wide` 采用 0.60×1.60 m 桌面，top z=0.40 m、thickness=0.04 m、front x=0.90 m。四腿中心 x=0.96/1.44、y=±0.74、z=0.18 m，真实 static collider 保留。Target 与 occluder 不移动，Camera/视觉/physics baseline 不变；完整参数见 [SCENE_INFRASTRUCTURE.md](SCENE_INFRASTRUCTURE.md)。

`task_region_y_min=-0.30`、`task_region_y_max=0.30` 为几何 metadata；没有自动 workspace boundary 或 termination。Workspace 继续使用实际 collider 保守 OBB + 已验证 URDF FK，检查 observation q 与 joint limits。SAFE 表示当前静态 observation 构型满足诊断净空/粗 task-region 条件，不代表路径或 grasp IK 一定可行。

当前阶段以 RL-ready infrastructure + state/action interface 为终点；不接入 RL algorithm / training / 最终 reward，具体任务设计后续结合外部导师意见决定。

### C3.7 实测 safety / workspace

Safety 证据：`generated/evidence/safety_profiles/20260930_231106_102389/summary.json`、`runtime.log`、`audit.json`。同一个实际 runtime pose 下，对请求 `[0.06,0.01,0.01]` 分别计算 profile 输出，并各执行一个真实 physics step 验证写入命令：

| 保守净空下界（m） | manual_safe 输出 | task 输出 |
| --- | --- | --- |
| 0.589798 | [0.06,0.01,0.01] | [0.06,0.01,0.01] |
| 0.059691 | [0.06,0.01,0.01] | [0.06,0.01,0.01] |
| 0.029821 | [0.018443,0.003074,0.003074] | [0.06,0.01,0.01] |

单位依次为 m/s、m/s、rad/s。实际 step 的写入值与表一致（float32 精度）；task 无 clearance 自动降速。manual 的第三行还包含 yaw surface-speed 项，所以 vx 小于 0.02 m/s。

两种 profile 各完成 tabletop edge、front-leg forward、front-leg lateral、rear-leg yaw 的真实首次接触、持续请求方向过滤和退离。manual 用真实 Carb key injection 与 localhost 用户入口；task 由诊断明确请求 0.02/0.01 m/s、0.01 rad/s 低速接触，不测试高速撞击。首次事件后 live PhysX planar velocity 已清零，退离后实际 active contact 与 safety latch 清除。

manual 四例最大 contact 后平面漂移约 2.835/1.153/0.839/0.838 mm；task 为 0.881/0.847/0.839/0.839 mm（含物理残余及允许的切向运动）。各例报告的负 separation penetration proxy 均为 0；不代表完整 mesh penetration metric。无 NaN、crash、PhysX explosion。桌面事件的 slab=true/leg=false，桌腿事件的 slab=false/leg=true；合法 target–table 接触不触发 unsafe aggregate。legacy 实测在 home root x≈0.44820 m 停止，未接触桌子。

真实 contact 原格式证据分别为 `generated/evidence/runtime_collision_safety/20260930_225318_091077/summary.json`（manual）和 `.../20260930_231246_019172/summary.json`（task）。最终 profiles 报告复用本轮已通过的 manual contact 结果，重新验证 requested/executed、task contact 与 legacy；没有伪造或迁移历史 evidence。

Workspace 证据：`generated/evidence/wide_table_workspace/20260930_232044_135000/`。新旧实际 collider audit 分别来自本轮 runtime；两组共用原 `table_edge_workspace.run_analysis`、同一网格与标签定义。每组 x=0.30…1.10 m（0.05 m）、y=−0.60…0.60 m（0.10 m）、yaw=−45/0/+45°，各 663 samples；中央 metadata 子集各 357 samples。

| 桌子 | 全网格 SAFE / CONSTRAINED / COLLISION–INVALID | 中央 SAFE / CONSTRAINED / COLLISION–INVALID | 中央 base–leg OBB overlap |
| --- | --- | --- | --- |
| 原 0.80 m | 250 / 89 / 324 | 154 / 19 / 184 | 152 |
| Wide 1.60 m | 296 / 71 / 296 | 190 / 13 / 154 | 0 |

全网格 SAFE 增加 46（18.4%），中央 SAFE 增加 36（23.4%）；wide 中央 base–leg 最小净空下界约 51.13 mm。网格两端仍是 ±0.60 m，结果表示 Y 向可用样本覆盖改善，不声明已证明一个更大的连续可达区间。中央仍有 arm/table 等保守几何约束，不能把 metadata 当作任意 robot q 都安全的区域。

`original/` 与 `wide/` 各保存 `workspace_samples.csv`、`summary.json`、`workspace_xy.png`；顶层另有 actual collider audit、配置、target 稳定/两次 reset 结果、real_intrinsics RGB/raw Depth/preview。Wide target 稳定到 (1,0,0.425) m，推荐观察姿态下目标完整入画，最小像素余量约 64.69 px。

两次早期失败报告保留在 `safety_profiles/20260930_224006_230697/`、`.../20260930_225145_792768/`：分别是桌面焦点变化清除诊断按键、低速从出生点接近桌腿超过诊断步数上限。已调整诊断输入注入与接触前安全起点，不改正常 GUI 焦点停止语义，不改 safety/physics 参数；两者不是 PhysX instability。

Wide occlusion 实测：`generated/evidence/occlusion_scene/20260930_232427_299101/report.json`，initial/reset 遮挡约 53.41%/53.14%/53.14%，仍可见 1058/1061/1061 个 target 投影像素，RGB/Depth sanity gate 均通过，原 C2 mesh corridor 为 BLOCKED。两次 reset、同一 Camera、固定 light/renderer 正常；target/occluder 未改 pose。

旧 `occlusion40` 当前回归：`generated/evidence/occlusion_scene/20260930_232819_895950/report.json`，相同三次遮挡结果、corridor BLOCKED、两次 reset PASS。旧 `tabletop40` 本轮 profile audit、真实 contact/control/reset 和离线原配置逐字段比较通过。Mission 01/02 本轮未重复执行，保留 C3.6 已验证的 staging compatibility，未改 task/grasp/control/Camera 基线。

## C3.10.1 Contact Semantics Audit

**结果：PASS-B，历史 metric mismatch。** RuntimeBaseSafety、ContactObservation、GPU contact adapter、资产及 physics 均未修改。C3.10 的 `3.9116527 mm > 3 mm` FAIL 原始 JSON/log 保留，SHA-256 校验一致；本轮没有把3 mm改为4/5 mm。

在相同 tabletop40 / manual_safe / dt=1/120 s 下，使用正式资产、初始化、四轮支撑、Gripper hold、PlanarBaseController、ContactObservation 和 RuntimeBaseSafety。诊断默认 headless，AppLauncher 不启用 Camera，不创建 render product，不渲染 viewport。每设备重复三次历史桌沿、近似纯法向桌腿、斜向桌沿，以及对应桌沿/桌腿接触后全零指令参考，共 CPU 15 + CUDA 15 个真实接触/退离用例。

首次接触后立即写零 planar velocity；随后逐 physics step 记录1 s 的 body/world requested/applied command、root pose/velocity、point/normal/separation。法向先用实际 collider centers 和接近方向检查，再统一成 obstacle→robot 的 outward normal；positive worsening 定义为 `−normalize(outward.xy)`。切向与此平面法向正交，yaw 单独记录，本轮这些用例均请求零 yaw。桌沿真实 pair 为 link6 merged collider↔Table/Top，桌腿为 root collider↔Leg_0_1；GPU root 路径仍是 body representative，不宣称精确 collider handle。

三次重复的1 s最大累计位移范围（mm）：

| 用例 | CPU total / worsening normal / tangent | CUDA total / worsening normal / tangent |
| --- | --- | --- |
| historical_table_edge，body请求[0.2,0,0] | 2.839–2.858 / 0.820 / 2.718–2.738 | 3.912 / 0.828 / 3.823 |
| A_normal_leg，body请求[0.1,0,0] | 1.153 / 0.852 / 0.776 | 0.842 / 0.838 / 0.075 |
| B_diagonal_table_edge，body请求[0.2,0.05,0] | 19.955 / 0.691 / 19.943 | 19.948 / 0.827 / 19.931 |
| 桌沿接触后全零请求参考 | 0.833 / 0.830–0.831 / 0.056–0.067 | 0.833 / 0.830 / 0.069 |
| 桌腿接触后全零请求参考 | 0.839 / 0.837 / 0.045 | 0.840 / 0.839 / 0.055 |

表中是同一 FIRST CONTACT anchor 下的 root displacement 分解，不将法向漂移写成0。CPU A的约15 μm额外root法向变化及切向差异保留；其最小separation反而略大于全零参考，不能据root总位移推断实际penetration增加。CPU/CUDA contact manifold、起始间隙及保留切向值存在差异，不要求trajectory byte-identical。

所有 held-approach 的 applied worsening normal translation≤约1.5e−19 m/s（已有检查容差1e−8 m/s）；首次live PhysX vx/vy/wz为零，退离后active contact/latch均清除。历史桌沿的典型 requested normal/tangent约0.199962/0.003892 m/s，applied为约0/0.003892 m/s；斜向请求约0.198989/0.05388 m/s，applied为约0/0.020 m/s，保留合法切向且受原manual近接触速度限制。

**Separation确实在1 s内减小，未宣称它恒定。** CPU三个primary case的最小reported separation分别为2.294、1.624、2.333 mm；CUDA为1.525、0.466、1.533 mm，全部为正。全零指令参考也有约0.83–0.85 mm root漂移及正间隙下降；CUDA桌沿参考最小1.560 mm、桌腿参考0.466 mm。这支持物理残余/接触几何变化的解释，没有记录到负separation或未被过滤的压入指令，不归因为GPU normal sign/backend错误。该separation仍只是已报告contact的proxy，不是完整mesh penetration proof。

总位移3 mm不适合作为允许tangent的核心安全判据：B例约20 mm的合法切向运动同样会被旧条件拒绝。旧GUI diagnostic现在保留3 mm及是否超出的信息项，semantic判据检查真实contact-point inward command（包括yaw项）、reported separation、retreat和finite/stability；没有新建更大的total阈值。新headless诊断提供每步trace和全零参考。**physical normal-motion numeric threshold = NOT FROZEN**，不将这些fixture的残余漂移提升成通用安全容差，不宣称已验证持续hard push。

CPU/CUDA各15个实测用例通过，30个实际trace的command/separation/fresh-contact/retreat检查通过。两份diagnostic语法检查和diff check通过。旧GUI keyboard/yaw四例入口本轮未重新执行；runtime/backend未变，因此没有重跑task profile或Mission01/02/03，不冒充新回归。

资源与设备结论见[CONFIGURATION.md](CONFIGURATION.md)。证据：[contact_semantics_audit/20261003_134033_198657/summary.json](../../generated/evidence/contact_semantics_audit/20261003_134033_198657/summary.json)，同目录含runtime.log、resource_snapshot.json、cpu_cases.json、cuda_cases.json及zero_reference。

> v1.0 历史证据政策：本文旧 generated 路径对应的 raw output 已在仓库外 pre-v1.0 archive 保留，可按 manifest 原路径查找；归档 SHA-256 与保留结论见 [V1_0_RELEASE.md](../version_log/V1_0_RELEASE.md)。
