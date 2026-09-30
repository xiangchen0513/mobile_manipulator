# Collision 与桌边工作空间基线（C3.5）

## 范围与结论

**C3.5 = PASS；COLLISION OBSERVABILITY = PASS；PHYSICAL HARD-CONTACT RESPONSE = DEFERRED。**

本轮审计实际 collider，建立外部接触分类、只读几何净空与小范围桌边采样。机器人资产、Common Action、C2 抓取、场景几何、接触参数、Camera、灯光与 renderer 均保持原基线。旧 base-table guard 保留。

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

`contact_observation.py` 在 PhysX 初始化之前给 rigid bodies 加 report API（threshold=0），订阅 PhysX contact report。输出 collider pair、分类、FOUND/PERSIST、contact point 数量、active pairs、累计 event count 和 latched 危险标志 `collision_any`。不输出力、冲量或 contact point 坐标。

必须在 `sim.reset()` 前启用 report API；初始化后补加曾遗漏 target–table 事件，已修正。新观测仅由诊断入口 opt-in，正常用户 missions 的控制行为不变。诊断检测到首次危险事件后，在下一 physics step 前清零 base 命令并停止推进。该机制尚未成为用户 mission 的在线安全控制器。

分类粒度受 fixed merge 限制：link6 的 gripper housing/camera mount 接触整体记为 `arm_*`；不能把同一合并 collider 的事件精确归属某个外壳。

## 旧 base-table guard

实现仍为 `scene/base_table_safety.py`：桌前沿 x=0.90 m，margin=0.12 m，允许的 robot front x=0.78 m，预测时间 0.15 s。使用整个机器人 visual-inclusive body bounds，预测正向世界 vx 与 yaw 扫掠；保留 lateral/retreat。

结论：**GUARD_CONSERVATIVE**。663 个样本中，250 个满足本轮 SAFE 条件，其中 192 个仍被旧 guard 禁止以 body vx=0.08 m/s 前进；295 个 base-only 无潜在桌碰撞样本也被禁止。

例：base=(0.40,-0.20) m、yaw=-45°，底盘净空下界 205.0 mm，观察姿态 arm/gripper 净空下界 221.5 mm；旧 visual envelope front x=0.8141 m，超过 0.78 m，因此仍触发 guard。

本轮不放宽 guard。离线 SAFE 并不证明运动路径及后续抓取可行，首次 contact 停止测试也不证明持续硬接触响应稳定。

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
