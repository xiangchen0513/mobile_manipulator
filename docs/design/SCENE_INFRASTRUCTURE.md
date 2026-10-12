# 场景基础设施——C0

## Robot / Scene / Task 分层

Robot 是完整 mobile manipulator（base、arm、gripper，以及模型中已有相机挂载结构）；其配置、action、mimic、physics 保持 Foundation Control 版本。Scene 只描述世界物体、几何、初始 pose、collision 与 rigid-body 属性。Task 未来负责目标、success、observation、grasp、reward；C0 不创建 Task。

项目目录约定：`launch/missions/` 放数字排序、独立启动且可观察的 tutorial-style GUI 示例；`tools/diagnostics/` 放自动 PASS/FAIL 与回归检查；`mobile_manipulator/tasks/` 仅在任务逻辑确有复用后创建；新 mission/diagnostic 的 JSON、截图、日志和关键状态存入 `generated/evidence/<name>/<run_id>/`。C0/C1 已有生成数据保留在原目录。

有桌面的 preset 共用 scene/backend 安全执行路径，不改变 common `[vx, vy, wz]` 语义。正常人工驾驶默认 `manual_safe`，接近 collider 时限速；自动 task 显式选择 `task`，取消接触前距离限速。两者均允许首次真实接触，在下一 physics step 前停止，随后过滤加重接触的命令并允许退离。旧固定桌前沿 guard 保留在 `legacy` 与已验证 C2 staging 的局部停点逻辑中，不代表正式桌边工作空间。详见 [COLLISION_WORKSPACE.md](COLLISION_WORKSPACE.md)。

GUI 原有 `Demo` 继续拥有 SimulationContext、robot、ground/light 和 planar support。新 scene builder 只创建额外世界物体，不再生成 ground/robot，也不修改 wheel support abstraction。

当前固定灯光、视觉/接触材质、renderer 与 clean RGB/Depth 的 C2.5 审计见 [VISUAL_ENVIRONMENT.md](VISUAL_ENVIRONMENT.md)。

## 场景选择与实现

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python launch/mobile_manipulator_gui.py                     # default empty
python launch/mobile_manipulator_gui.py --scene empty
python launch/mobile_manipulator_gui.py --scene tabletop40
```

未知 scene 由 argparse 明确拒绝。`empty` 不创建额外 prim，保持原有 GUI camera view、robot spawn、ground/support 和控制生命周期。

- [scene_cfg.py](../../mobile_manipulator/scene/scene_cfg.py)：纯配置、派生坐标与 preset 选择。
- [tabletop_scene.py](../../mobile_manipulator/scene/tabletop_scene.py)：同一个 builder 创建静态桌面/四腿及 dynamic target；更新 target 状态、恢复 initial state。
- [GUI](../../launch/mobile_manipulator_gui.py)：选择场景，在原 reset/step 中调用 scene reset/update；所有物理操作仍在 simulation main thread。

没有 registry framework、动态插件或场景继承体系。未来桌高变化应添加 config preset，复用 builder。

## tabletop40 几何语义与当前 preset

世界坐标沿用 x forward、y left、z up，桌子深度沿 +x，ground z=0。Robot root 初始 `(0,0,0.03)` 和 configured arm home 不变。

**FROZEN：table_height=0.40 m 表示桌面上表面的 world z，不是 cuboid center。**

以下其余尺寸、质量、材质与放置均为 **PROVISIONAL SCENE GEOMETRY / PHYSICS**，不是实车停车距离、实物桌测量或抓取可达性结论：

| 参数 | 当前值 |
| --- | --- |
| Table width（y） | 0.80 m |
| Table physical depth（x） | 0.60 m |
| Tabletop thickness | 0.04 m |
| Table front edge x | 0.90 m |
| Table center y | 0 m |
| Tabletop center | (1.20, 0, 0.38) m |
| Legs | 四根 0.04×0.04×0.36 m；外侧面距桌边 0.04 m |
| Leg centers | x=0.96/1.44，y=−0.34/+0.34，z=0.18 m |
| Target size / mass | 0.05×0.05×0.05 m / 0.10 kg |
| Target center depth from front edge | 0.10 m |
| Target initial clearance | 0.002 m |
| Target initial world pose | position=(1.00,0,0.427) m；identity quaternion wxyz=(1,0,0,0) |
| Scene object material | static/dynamic friction=0.5/0.5，restitution=0 |

公式：table_center_x=front_edge_x+physical_depth/2；tabletop_center_z=table_height−thickness/2；target_center_x=front_edge_x+target_depth；target_center_z=table_height+target_height/2+clearance。

**Table physical depth 与 target depth 是不同参数。** 物理桌深 0.60 m 不等于浅工作区深度；0.10 m 是目标中心距前沿的距离。本轮 target depth≤0.20 m，不表示已验证机器人能抓到它。

桌面和四腿都有 collision，未添加 rigid-body API，因此为 static colliders。没有 apron/前挡板，桌下中央开放。Target 有 visual、collision 和 dynamic rigid body，靠真实接触落到桌面，不固定目标以掩盖物理问题。

稳定 prim：`/World/Scene/Table`、`/World/Scene/Table/Top`、`/World/Scene/Table/Leg_0_0` 等四腿、`/World/Scene/Target`。原 ground/robot 仍为 `/World/Ground`、`/World/Robot`。

Safety-2A 新增 `TabletopSceneCfg.entity_roles` 语义声明，四个桌面 preset 共用：桌体/桌腿 Fixture，目标与可选遮挡块 Object；Robot 与 Ground 由角色解析器单独声明。静态蓝块仍是 Object，不改变其 collision 或动力学属性。未来货架/固定隔板需显式声明 Fixture，普通物品声明 Object，未注册实体不能作为安全 Object 放行。实际接触 category、Safety Decision 与 Task Evaluation 的边界见 [COLLISION_WORKSPACE.md](COLLISION_WORKSPACE.md)。

## experiment1_table50：第一版论文桌面场景

`experiment1_table50` 通过 frozen dataclass 的 `replace` 独立派生自 `occlusion40_wide`，复用原 `TabletopScene` builder 和 GUI 的 `--scene` 选择入口。旧 preset 的参数、名称及入口保持原样。

| 几何 | 新场景 |
| --- | --- |
| 桌板上/下表面 Z | 0.50 / 0.48 m |
| 桌板中心 Z / 厚度 | 0.49 / 0.02 m |
| 桌板尺寸（x × y × z） | 0.60 × 1.60 × 0.02 m |
| 四根桌腿尺寸 | 0.04 × 0.04 × 0.48 m；底部 Z=0，顶部 Z=0.48 m，与桌板下表面相接 |
| 红块初始中心 | (1.00, 0, 0.527) m；保持原 2 mm 初始化净空，通过正常重力和接触落桌 |
| 蓝块中心 / 底面 Z | (0.95, 0.04, 0.56) m / 0.50 m |

红块中心按 `table_height + target_size[2]/2 + target_clearance` 派生；蓝块中心按 `table_height + occluder.size[2]/2` 派生。几何为中心原点 Cuboid；可视与碰撞共用同一几何。其余物体尺寸、XY、颜色、质量、材质、角色、桌腿横截面及平面布局沿用旧场景。机器人、相机与控制参数不变。

现有抓取高度与抬升条件使用 `demo.scene.cfg.table_height`，红块高度也已参数化；蓝块旧 preset 的绝对 Z 保持兼容，仅新场景按桌高派生。旧 Mission/诊断仍限制到原验收场景，不将其 40 cm PASS 当作新高度的可行性证明。

后续论文命名中 `experiment1_table50` 的 50 表示桌板**上表面**离地厘米数；`experiment2_shelf` 仅为未来货架场景命名，本轮未注册或创建。新场景只验收几何、注册与基本加载，观察/抓取构型可行性留给下一阶段预实验。用户命令见 [COMMAND.md](../../COMMAND.md)。

## Reset 与验证

选择 target reset 方案 A：Keyboard R / socket reset 继续共用 `Demo.reset()`，同时把 target 恢复 configured pose、identity orientation、零初始速度；随后正常重力 settling。静态桌不移动。这里只扩展 robot demo 的 scene-state restore，不定义完整 Task reset。

```bash
python tools/diagnostics/check_tabletop_scene.py
python launch/mobile_manipulator_gui.py --scene empty --smoke
```

C0 diagnostic 复用实际 GUI Demo，检查 prim/collision/body、桌面高度、target 初始化和落桌稳定、robot/table 保守 AABB 间距、键盘 base 与 socket arm/gripper 共存、两种 reset。结果保存至 `generated/c0_scene/<timestamp>/analysis.json`、`trajectory.npz`、`tabletop40.png`。PNG 是 GUI viewport capture，不是 Camera sensor 输出。

Scene sanity 使用最后 1 s target position range<1 mm、position finite-difference speed<1 cm/s、target bottom 与桌面差<2 mm；这些仅是 C0 基础稳定性检查，不是 grasp/reachability 指标，也不改任何 Beta 门限。正常 interactive GUI 不运行这些诊断判据。

2026-09-29 C0 验证：tabletop40 GUI 重启及3000帧检查通过；runtime几何首步 robot/table x间距0.579829 m，桌面z=0.399999995 m，target最终center z=0.425000012 m、bottom z=0.399999994 m，最后1 s位置range/FD speed均为0。Base/Arm/Gripper共存、close/open、Keyboard R/socket reset均通过，有target–table接触且无robot–table接触记录。默认不传`--scene`的empty完整GUI smoke 7756步PASS，含Shift、调速、stop、90°body frame及runtime/reset。

动态几何采用USD body-local bounds加PhysX runtime pose；Fabric下不能把未回写的USD world transform当成动态状态。首轮旧bbox诊断记录保留但被修正后的[结果](../../generated/c0_scene/20260929_175258_641012/analysis.json)替代。[验证摘要](../../generated/c0_scene/verification_summary.json)保留日志复核：无PhysX Error/Fatal/traceback；Kit的用户Documents目录创建失败为独立环境报错，本轮未修改该目录。

## 后续难度路线（仅规划）

| Stage | 场景路线 |
| --- | --- |
| S0（当前） | 40 cm、open underside、deterministic |
| S1 | 55 cm；浅工作区可能约 0–0.05/0.10 m，待验证 |
| S2 | 74 cm；工作区可能进一步受限，待验证 |
| S3 | front barrier/apron、navigation parking error、object randomization |

当前实现 empty/tabletop40，以及在相同桌面上追加一个 static cuboid 的 occlusion40。40 cm 的预期浅工作区约 0–0.20 m 是后续实验规划，不是可达性判定。

实车 y 横移的 deadzone、较大 vy 才能可靠横移、x/yaw coupling 作为未来 Sim2Real execution effect 保留；本轮不改 BaseAction，不向 Isaac 注入人为 deadzone/coupling。

## 暂缓实现的内容

以上均不属于C0实现范围：Camera sensor/RGB/Depth后来由独立robot sensor层接入，见 [CAMERA_INFRASTRUCTURE.md](CAMERA_INFRASTRUCTURE.md)。IK、ground-truth grasp、occluder、visibility/reachability/graspability metrics、reward、RL、randomization、ROS2、Real adapter和真实横移模型仍未实现。

**NEXT = C1 Wrist Camera Simulation**：在 tabletop40 中实现和验证 RGB、Depth、intrinsics、extrinsics、camera motion following。C0 不进入 C1。

## C3：occlusion40

`get_scene_cfg('occlusion40')` 返回相同 `TabletopSceneCfg` 基线，加一个可选 `OccluderCfg`。`TabletopScene` 复用既有桌面、四腿、target 与 static cuboid 创建逻辑；`tabletop40` 的 `occluder=None`，原几何、质量、材质、target reset 不变。Scene 只生成物体；相机仍属于 Robot，观察与几何取证放在 mission/task 辅助代码。

新增 `/World/Scene/Occluder`：尺寸 x-depth/y-width/z-height=`0.045/0.08/0.12 m`，中心 `(0.95,0.04,0.46) m`，identity orientation。其底部 z=0.40 m，static collider，无 RigidBodyAPI，不可推动；简单蓝色 `UsdPreviewSurface`，复用 scene 接触材质 `0.5/0.5/0`。它与初始 cube 沿 x 分离 2.5 mm，未移动或缩放 cube。

GUI 对两个有桌面 preset 使用同一 contact-aware base runtime。C3 仅移动 arm 到既有 `real_intrinsics` 推荐观察姿态，不发 base motion command、不执行 C2 grasp。静态障碍物 reset 后保持 configured pose；target 仍复用现有 dynamic reset 与重力 settling。

用户入口为 `launch/missions/03_occlusion_scene.py`；开发诊断为 `tools/diagnostics/check_occlusion_scene.py`，后者自动检查初始几何、RGB/Depth 部分遮挡、C2 mesh corridor 干扰和两次 reset 后退出。验收证据及原 C2 base staging 的适用边界见 [OCCLUSION_SCENE.md](../tasks/OCCLUSION_SCENE.md)。未定义 RL visibility/reward/graspability metric，也未做 base reposition 或遮挡恢复。

## C3.7：独立 wide task presets

`tabletop40_wide` / `occlusion40_wide` 继续复用同一 `TabletopScene` builder，仅把 Y 长度改成 1.60 m。旧 `tabletop40` / `occlusion40` 的原有配置值不变，新 metadata 字段在旧 preset 为 `None`。

| 参数 | Wide baseline |
| --- | --- |
| Table X depth / Y length | 0.60 / 1.60 m |
| Table top height / slab thickness | 0.40 / 0.04 m |
| Front edge / top center | x=0.90 m / (1.20,0,0.38) m |
| Slab bounds | x=[0.90,1.50]，y=[−0.80,0.80]，z=[0.36,0.40] m |
| 四腿尺寸 | 0.04×0.04×0.36 m，static collider |
| 四腿中心 | x=0.96/1.44，y=±0.74，z=0.18 m |
| Central task region metadata | `task_region_y_min=-0.30` / `task_region_y_max=0.30` m |
| Target initial position / size | (1.00,0,0.427) m / 0.05×0.05×0.05 m |
| Wide occluder position / size | (0.95,0.04,0.46) m / 0.045×0.08×0.12 m |

四腿随桌面外移，中央 region 到最近桌腿内侧 y=±0.72 m 的横向距离为 0.42 m；扣除 chassis/wheel 的未旋转横向半宽约 0.26 m 后约剩 0.16 m。Yaw、arm 姿态与接近路径仍需 collider 检查，这段 metadata 不保证任意构型安全，不限制 action，也不生成 reward/episode termination。

相机继续使用 `real_intrinsics` 与 `[-4,-94,-2.6,-0.5,34,-2.3]°` 推荐观察姿态。Target/occluder、材质、照明、renderer、noise 状态及 C2 grasp 未调整。`occlusion40_wide` 保留 partial occlusion + original-style direct grasp corridor BLOCKED 的任务语义。

Runtime safety 共用统一执行路径：`manual_safe` 为人工 GUI 默认，`task` 显式取消 pre-contact slowdown，`legacy` 保留旧 guard 与 C2 staging 兼容。碰撞观测保留原 `base_table` / `arm_table` / `gripper_table`，另提供 `robot_table_slab` / `robot_table_leg` / `robot_occluder` 和各 robot group 的 slab/leg 信号。桌腿接触仍由 runtime safety 处理，仅作为 safety/diagnostic concern，不定义为核心 learning objective。

当前阶段终点为 RL-ready infrastructure + state/action interface，具体算法、训练框架和最终 reward 尚未接入。

**C3.7 = PASS。** Wide tabletop 的实际 geometry、stable target、两次 reset 与 real_intrinsics 观察通过，证据在 `generated/evidence/wide_table_workspace/20260930_232044_135000/`。同网格 SAFE 从 250 增至 296，中央 subset 从 154 增至 190；中央 base–leg OBB overlap 为零，最小净空下界约 51.13 mm。该结果是离线静态构型筛查，不是 motion planner 或 RL metric。

Wide occlusion 的 `generated/evidence/occlusion_scene/20260930_232427_299101/report.json` 检查 initial + 两次 reset：目标遮挡约 53.1–53.4%，仍有清楚的 RGB target 部分与一致 Depth，原 C2 mesh corridor BLOCKED。旧 `occlusion40` 当前回归为 `.../20260930_232819_895950/report.json`，结果保持。原 tabletop40 config 数值与 HEAD 逐字段一致；所有运行保持单 Isaac Sim 实例。

> v1.0 历史证据政策：本文旧 generated 路径对应的 raw output 已在仓库外 pre-v1.0 archive 保留，可按 manifest 原路径查找；归档 SHA-256 与保留结论见 [V1_0_RELEASE.md](../version_log/V1_0_RELEASE.md)。
