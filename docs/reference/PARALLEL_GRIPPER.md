# 可选平行夹爪：实现与定向验收

> 2026-12-06 当前状态补充：默认 parallel，唯一选择值位于 `mobile_manipulator/config/values/gripper.yaml: selection.type`，`gripper_cfg.py` 负责读取。旧正文中直接编辑 GRIPPER_TYPE 的操作说明为历史入口；蓝色遮挡物现已动态化。历史 PASS/FAIL 保留原范围；本轮仅完成离线检查，物理回归 NOT RUN，见 [收尾报告](../archive_legacy_codex/version_log/FOUNDATION_PRE_RL_FREEZE.md)。

基线：`d5445bdb`；当前工作区在 `gripper_cfg.py` 中选择 `parallel`（保留用户已有选择）。本模型是论文实验用功能替代模型，**不是实机 G2 内部机构或已标定力学模型**。本轮没有提交或创建 tag。

## 1. 机构与实际 DOF

复用原夹爪基座（USD 已合并到 `xarm_link6`），左右各一个刚性手指，各通过一个 Prismatic Joint 连接基座。整车实际为 9 个刚体、8 个关节坐标（Arm 6 + Gripper 2），保留原浮动底盘。夹爪只有一个独立开合命令。

左侧 linear force Drive 主动驱动；右侧用一个 PhysX mimic 同步，`q_right - q_left = 0`，无独立 Drive。`gearing=-1, offset=0, naturalFrequency=0, dampingRatio=0` 表示不启用 mimic compliance。这属于机械同步约束，不是无限力 Drive；离散求解仍有微小同步误差。

Isaac Sim 4.5 自带 `omni.physx.tests/.../PhysxMimicJointAPI.py` 的 Prismatic 测试及本轮运行验证支持该结构，单 DOF mimic 使用 `rotX` 实例名并不把平移关节变成旋转关节。旧六个旋转关节及四个 knuckle 刚体在新资产层中停用，旧文件未改变。

## 2. 资产、视觉和控制组织

- [选择入口](../../mobile_manipulator/config/gripper_cfg.py)：文件顶部 `GRIPPER_TYPE` 可设为 `legacy_g1` / `parallel`；资产与控制统一读取。
- [新模型参数](../../mobile_manipulator/config/gripper_parallel_control_cfg.py)；旧 `gripper_control_cfg.py` 原样保留。
- [新 USD 层](../../description/parallel_gripper.usda)与[构建脚本](../../tools/model/build_parallel_gripper.py)：引用只读旧资产，仅覆盖新夹爪部分，不复制整台机器人或重导入 URDF。
- [资产工厂](../../mobile_manipulator/assets/mobile_manipulator_cfg.py)：复制旧配置后选择独立资产、名称映射和初始位置；只在 Articulation 创建前选择。
- 复用 [GripperTarget](../../mobile_manipulator/control/gripper_target.py)、原 Runtime/Teleop、ContactSafety 及[历史真值抓取任务](../../mobile_manipulator/tasks/legacy/ground_truth_grasp.py)（原顶层转发已于 infra02 退役）。公共动作语义不变。

最终外观复用原 G1 基座、外壳、左右手指 Visual Mesh 和原材质引用。手指网格只按包络中心平移对齐，不缩放、不变形，分别成为新手指刚体的视觉子节点。无法适配直线运动的旧内部连杆隐藏；不重现原 G1 连杆动画。

原手指约 31.9 mm 厚，不能直接套在中间版本的 12 mm 方块上。最终每指显式建立一个独立 `parallel_shape` 凸包碰撞体，引用相同网格和变换；旧 `collisions` 子树停用。视觉本身无 Collision/RigidBody API，不增加刚体或碰撞体。碰撞体标记为 `guide`，不重叠渲染；孔洞及凹槽会被凸包填平，属于简化碰撞近似，不能用于穿孔/精细凹槽操作。新碰撞几何变化后重新执行接触与抓取验证，中间方块版本 PASS 不代替最终版。四个旧 knuckle 去除后末端载荷比 G1 减少约 0.113 kg；这是新模型的动力学差异，不能视为实机等效。Arm 原驱动和质量参数未调节。

在 `mobile_manipulator/config/gripper_cfg.py` 中设置 `GRIPPER_TYPE = 'parallel'`，然后使用原 GUI 启动命令，无需添加夹爪参数。例如在已激活的 Isaac Lab 环境中：

```bash
python launch/mobile_manipulator_gui.py --scene experiment1_table50 --device cuda:0 --base-safety-mode task --camera-preview --camera-profile real_intrinsics --kit_args="--/renderer/multiGpu/enabled=false"
```

将同一文件中的 `GRIPPER_TYPE` 改为 `'legacy_g1'` 即可恢复旧模型；修改后须重启实例。GUI 不再提供夹爪选择参数，避免两处配置相互覆盖。平行夹爪诊断脚本也读取此配置，若选了旧模型，会在启动 Isaac 前退出并提示。示例含相机预览，但本轮定向验证未启用 wrist camera。不要同时运行多个 Isaac 实例。

## 3. 开度映射及参数

`q_left_target = 0.043 × g_cmd` m，右侧由同步约束跟随；名义净夹口宽度 `w = 0.002 + 2q = 0.002 + 0.086g_cmd` m。g 为 0 / 0.5 / 1 时，对应 2 / 45 / 88 mm。接触阻挡时实际开度不必等于命令开度。

| 参数 | 最终设计 |
| --- | --- |
| xArm 末端 → 夹爪基座 | 原固定变换：平移零、旋转单位；不改变安装关系 |
| TCP 相对基座 | `(0, 0, 0.172)` m，原约定 |
| 单指外形包络 X/Y/Z | 32 / 31.92934 / 66.92934 mm；G1 原网格 |
| 手指包络中心 Z | 基座坐标 0.1285 m；指端约 0.161965 m，TCP 仍在其前方约 10 mm |
| 单指质量 | 0.048304 kg，沿用旧 finger 的工程质量 |
| 质心/惯量 | 包络中心；以新包络长方体计算正定主惯量 `m/12 × (b²+c²)`；功能性近似，未做实机标定 |
| 运动轴/限位 | 左侧基座 +Y、右侧 −Y；各 `[0, 0.043]` m |
| Drive | 左侧位置目标、force 模式；stiffness 2000 N/m、damping 30 N·s/m |
| 最大驱动力 | 主 Drive 10 N 广义力上限，不能解释成每指 10 N 接触力 |
| 速度 | 两个关节上限 0.05 m/s；正常命令目标变化率上限 0.04 m/s |
| 摩擦/重力 | 保留原场景材料/重力及真实刚体响应；未新增摩擦调参 |

正常 Hold 继续写位置目标。危险接触的共享安全 Hold 使用实际 driver 坐标，立即生效，不经过正常命令限速。显式 Reset 同时复位两个平移坐标；运行中不覆盖实际关节状态。命令限速只对新配置启用，旧 G1 行为保持原样。

## 4. 平行性的来源

Prismatic Joint 只允许一维平移，锁定手指相对基座的旋转自由度，因此夹面姿态由机构定义保证。mimic 负责左右位移同步，不承担六旋转机构中的姿态补偿。两者与 Drive 的有限平移保持能力分别检验：夹面角、左右位移差、实际位置相对目标的误差以及整条机械臂的位姿变化。

## 5. 最终模型实测

验收入口：[check_parallel_gripper.py](../../tools/diagnostics/check_parallel_gripper.py)。自由运动/温和接触和抓取/释放串行使用独立实例，禁止并发；每次外部 timeout 180 s、App 创建后内部时限 150 s。设备 `cuda:0`，RTX 3090，保留多 GPU 渲染规避设置，物理步长 1/120 s。

自由运动与接触证据：[报告](../../generated/evidence/parallel_gripper/20261013_131903_387578/report.json)、[逐帧测量](../../generated/evidence/parallel_gripper/20261013_131903_387578/trace.json)、[实际渲染截图](../../generated/evidence/parallel_gripper/20261013_131903_387578/visual_mid.png)。该次运行退出正常，PASS；场景 `experiment1_table50`。随后仅清除 collider 上无效的旧渲染材质引用（两条 `material:binding=None`），物理几何、材料参数及约束未改变；不重复接触测试。

| 检查 | 最终网格模型实测 |
| --- | --- |
| g=1 / 0.5 / 0 稳态净开口 | 87.99959 / 45.00011 / 2.00041 mm |
| 自由运动最大左右差 | 0.00125 mm 以下 |
| 自由开合、Hold、Reset | PASS，复位两指均打开 |
| 低速单侧接触 | 2 mm/s、4 mm 目标行程；只有左指承受测试块接触；峰值 2.409 N |
| 接触时最大夹面偏角 | 约 0.00000226° |
| 接触时最大左右位移差 | 0.001278 mm |
| 接触保持时 driver 目标/实际 | 17.500 / 18.64642 mm；受阻偏差约 1.146 mm |
| 机械臂整体变化 | 工具基座平移 2.011 mm、旋转 0.0464° |
| 接触解除后的开口/目标跟踪 | 53.00009 mm；稳态 driver 误差 <0.000133 mm，接触反力消失 |

角度接近数值精度时仅说明仿真刚体约束保持良好，不能解释成实机微角度精度。新判据为夹面/相对基座偏角均 <0.1°、左右位移差 <0.1 mm、关节限位允许 10 µm 数值余量；自由空间稳态目标误差 <1 mm、稳态波动 <0.1 mm。测试块反力超过 40 N 立即停止。旧 Beta3 判据没有改变。


物理抓取与释放证据：[报告](../../generated/evidence/parallel_gripper/20261013_132230_673904/report.json)、[逐帧测量](../../generated/evidence/parallel_gripper/20261013_132230_673904/trace.json)。最终配置，`tabletop40`，一次 trial PASS，App 创建后约 53.3 s 完成。

| 检查 | 最终网格模型实测 |
| --- | --- |
| PhysX 实际关节/刚体数量 | 8 / 9；主/从刚度 2000 / 0，阻尼 30 / 0，最大力 10 / 0；双侧限位 0–0.043 m、速度上限 0.05 m/s |
| 全抓取过程最大夹面偏角 | 约 0.00000249° |
| 全抓取过程最大左右差 | 0.05356 mm，低于 0.1 mm 检查线 |
| 抓住后的净夹口 | 50.00215 mm，目标物宽 50 mm |
| 抬升保持 | 保持 0.5 s，物体底部 Z=0.51198 m，高于 0.40 m 桌面约 112 mm；双侧真实接触保持 |
| 物体相对夹爪漂移 | 0.09582 mm |
| 释放 | 只命令 g=1，物体靠重力落回；最终底部 Z≈0.40000 m，夹口约 87.99995 mm |

没有写入物体位姿、附着约束、关闭必要碰撞或物体重力。运行时读值是 PhysX tensor getter 的 Drive/限位配置，不是接触力标定；单侧测试块反力另外从接触冲量除以物理步长得到。

## 6. 驱动偏差、失败记录与限制

- 中间版本直接阶跃开度时，左右瞬态差约 0.1135 mm，超过新设 0.1 mm 检查线。仅为新模型增加 0.04 m/s 目标限速后自由空间通过。
- 中间版本 20 N 驱动的抓取阶段出现 0.1002 mm 同步差并停止；夹面偏角仅约 0.0000024°，不是指节翻转。针对现有 100 g 物体改为更温和的 10 N 上限后，方块版本抓取/抬升/释放通过，最大同步差约 0.0531 mm。没有放宽检查线或改旧验收规则。输出力上限与残差相关的对照支持这个调整，但没有直接测量内部 mimic 约束力。
- 早期把临时接触块停用后立即 Reset 的合并诊断，在任务入口触发原有 attitude/arm hold 异常；其之前的自由空间、Reset、接触和恢复已通过。尚未确认删除 live PhysX shape 与异常之间的确切机制。最终诊断让测试块保持到实例结束，抓取使用下一个独立实例，不改 GUI Reset 或安全状态机。
- 物体被夹住时约 24 mm 的 driver 对闭合目标偏差是物体阻挡产生的正常有限力抓取，不等于机构变形；不得通过位置覆盖消除此偏差。当前验证不是夹持力标定、寿命测试或任意外力下的稳定性证明。
- 未改变蓝色固定物的物理属性；温和接触使用额外固定 Object 测试块，距左夹面 2 mm，以 2 mm/s 命令短行程 4 mm，然后真实打开撤离。保留 Fixture/Unknown 安全规则、所有原红蓝物体及桌面位置。

## 7. 旧模型及 Foundation 影响

所有原 USD/URDF、旧 G1 参数、原 Beta3 条件、安全角色与过滤规则保持不变。任务开始时的 13 个旧 USD 加 `COMMAND.md`、`代办.md`、旧审计报告共 16 个文件，结束前逐一核对 SHA-256，16 项均与开始时一致；不覆盖用户已有修改。

共享控制改动使用配置选择关节名称、单位和新模型限速；旧模型仍使用原 0.85 rad 映射。公共抓取仅适配模型对应的开/闭容差及诊断关节列表，原双侧接触、0.5 s Hold、抬升与滑移条件未削弱。

C3 的 `direct_grasp_obstruction` 使用历史 G1 mesh/pose 证据，不能复用于新夹爪。因此新模型调用该专用遮挡诊断会明确报错，要求 `legacy_g1`；普通场景加载、手动操作及公共物理抓取不受这个限制。新几何的遮挡 corridor reference 需要另行验收，不能把旧 PASS 直接继承。

## 8. 验证范围

- 静态：新旧配置和资产独立性、关节数量/类型/限位、驱动、质量惯量、安装/TCP、视觉与新碰撞网格变换一致、无额外碰撞/刚体、基座/Arm/Camera USD 属性不变。
- 定向单元测试：`tests.test_parallel_gripper`、`tests.test_contact_safety`、`tests.test_contact_policy`，共 49 项；另做语法、构建重现性、旧文件 hash 和 `git diff --check`。
- 最终 CUDA 定向集成：`experiment1_table50` 自由开合/Hold/Reset/温和接触与撤离恢复；`tabletop40` 原动态红色目标抓取、抬升、Hold、真实释放。具体结果和证据见第 5 节。
- 未运行：旧 Beta 全量回归、完整 Mission/CPU-CUDA 双端测试、相机/GUI 人工按键专项、固定蓝物体侧面多姿态接触、50 cm 桌面抓取可行性、实机 G2 标定及训练。

复现定向仿真时先核对宿主进程，再顺序执行以下开发命令（每次退出后确认实例完全结束）：

```bash
timeout 180s python tools/diagnostics/check_parallel_gripper.py --phase motion-contact --scene experiment1_table50 --device cuda:0 --kit_args="--/renderer/multiGpu/enabled=false"
timeout 180s python tools/diagnostics/check_parallel_gripper.py --phase grasp --device cuda:0 --kit_args="--/renderer/multiGpu/enabled=false"
```

构建重现性检查通过；最终 `description/parallel_gripper.usda` SHA-256：`3657cda67d00bd67ded586ec792dc46a35f72898580bdf779231cc61387bd5ca`。旧资产 hash 对照、报告链接检查及 `git diff --check` 均通过。

## 9. 文件和工作区

本轮修改：`launch/mobile_manipulator_gui.py`、`mobile_manipulator/assets/mobile_manipulator_cfg.py`、`mobile_manipulator/control/gripper_target.py`、`mobile_manipulator/tasks/ground_truth_grasp.py`、`mobile_manipulator/tasks/occlusion_scene.py`。

本轮新增：`description/parallel_gripper.usda`、`mobile_manipulator/config/gripper_cfg.py`、`mobile_manipulator/config/gripper_parallel_control_cfg.py`、`tools/model/build_parallel_gripper.py`、`tools/diagnostics/check_parallel_gripper.py`、`tests/test_parallel_gripper.py`、本报告。

原有未提交内容仍保留：`COMMAND.md`、`代办.md`、`docs/design/GRIPPER_IMPLEMENTATION_AUDIT.md`。原人工退离、IK 锁定体验、README 状态机和蓝物体动态化待办均未实施。运行日志、逐帧 trace、截图只保存在被忽略的 `generated/evidence/`，不加入版本库。本轮不自动 commit/tag。当前配置保留用户已设置的 `parallel`；本次配置入口整理不修改模型或物理参数。

配置入口调整验证：两种类型的配置解析及非法值检查、8 项平行夹爪定向测试、入口语法/引用检查与 `git diff --check`。本次未启动 Isaac，前述物理验收证据复用自模型和参数相同的上一轮。

## 10. 外部装饰连杆视觉优化（历史中断与本轮验收）

新增两个 G1 外部连杆 Visual Mesh，以纯 Xform/Mesh 挂在 `xarm_link6/parallel_visuals` 下；不恢复旧旋转关节，不添加刚体、碰撞、Drive 或 DOF。`mobile_manipulator/scene/gripper_visuals.py` 分别读取左右实际 Prismatic Joint 位置，仅更新装饰连杆变换，以近似旋转和沿杆长缩放连接固定端与手指端。GUI 在读取物理状态后更新视觉，不写入关节实际位置或控制目标。

此前离线静态比较：原有 102 个 composed Prim 的类型、启用状态、API、属性及关系保持一致；新增 5 个纯视觉 Prim，不含 Physics/PhysX API；打开、中间、闭合的连杆端点计算及左右不同实际开度的独立跟随检查通过。前文 SHA-256 指的是添加装饰连杆前的物理验收资产；当前视觉资产的文件内容已变化。`description/parallel_gripper_visual_baseline.usda` 暂存该比较基线，不作为新的模型选择入口。

2026-10-13 20:07 的一次 `--phase visual --scene empty --device cuda:0 --kit_args="--/renderer/multiGpu/enabled=false"` 检查未进入场景加载：换机后宿主为双 RTX 3070 Ti 8GB、裸机 Linux，内核 IOMMU domain 为 `Translated`。Kit 在启动约 3.25 秒时显示阻塞式 `IOMMU Enabled` / zenity 弹窗，外层 180 秒超时退出（124）。打开/中间/闭合的实际渲染检查为 **NOT RUN**，整体视觉优化为 **PARTIAL**，不能沿用此前物理抓取 PASS 作为本次视觉验收结果。

日志来源：`kit_20261013_200733.log`（Isaac Sim 4.5 的 Kit 日志目录）；证据目录 `generated/evidence/parallel_gripper/20261013_200733_510037/` 未生成验收报告或截图。宿主检查确认实例已退出；系统盘 `/dev/sdb2`、`/dev/sdb3` 仍为读写挂载，本次启动日志未见磁盘 I/O/EXT4 或 NVIDIA Xid 错误，但 RTL9210 系统盘所在 USB 2-4 有 U1/U2 启用失败记录，不能据此排除历史宿主异常。

依照 AGENTS.md 的超时及宿主异常保护要求，停止新增仿真。未修改 BIOS、内核启动参数、驱动或夹爪物理配置，未进行新的碰撞/抓取测试，未 commit/tag。后续先处理并核查宿主 IOMMU 配置，再补一次视觉验收。

### 2026-10-13 20:40：VT-d 关闭后的视觉验收 PASS

用户在 BIOS 关闭 VT-d 并重启后，本次重新检查双 RTX 3070 Ti 8GB、约 57 GiB 可用内存、系统盘读写挂载和宿主进程。IOMMU 设备组为空；内核仍有 DMAR 表解析失败记录，但实际 Kit 日志明确为 `IOMMU is disabled.`，没有 IOMMU 模态弹窗。未修改系统设置。

首次选择 `cuda:0` 时，GPU 0 没有活动显示输出，在 Vulkan presenting queue / swapchain 初始化阶段段错误退出（139），未加载场景。证据保留在 [203658 启动记录](../../generated/evidence/parallel_gripper/20261013_203658_032312/startup_status.json)。随后核实 GPU 1（PCI 67:00.0）为显示活动设备；用户明确要求改用 `cuda:1`。当前 Isaac Lab AppLauncher 同时根据 `--device` 设置 `active_gpu` 与 `physics_gpu`，因此本机 GUI 应选择有显示输出的 GPU 1，而不能只按空闲显存选择 GPU 0。

首次 `cuda:1` 已进入仿真，但诊断在记录路径时调用不存在的 `XformOp.GetPrim()`，截图前失败，保留 [203836 失败报告](../../generated/evidence/parallel_gripper/20261013_203836_681692/report.json)。本轮仅将诊断改为 `GetAttr().GetPrim()`，离线验证后确认实例退出，再顺序重测；同时补入 Reset 后的实际开度、视觉端点和截图检查。未修改运行时视觉算法或正式模型。

最终命令：

```bash
python tools/diagnostics/check_parallel_gripper.py --phase visual --scene empty --device cuda:1 --kit_args="--/renderer/multiGpu/enabled=false"
```

最终 [report.json](../../generated/evidence/parallel_gripper/20261013_203958_955846/report.json) 为 PASS，进程退出码 0；App 创建后约 34.46 秒完成，共记录 1200 个物理步。保留 [Kit 日志](../../generated/evidence/parallel_gripper/20261013_203958_955846/kit.log) 和 [逐步数据](../../generated/evidence/parallel_gripper/20261013_203958_955846/trace.json)。退出后在宿主进程空间确认无残留 Isaac/Kit 实例。

| 状态 | 实际夹口 | 视觉结果与截图 |
|---|---:|---|
| 打开 | 87.99964 mm | 两侧展开，装饰连杆连接连续；[截图](../../generated/evidence/parallel_gripper/20261013_203958_955846/visual_open.png) |
| 中间 | 45.00009 mm | 连杆随实际指位回收；[截图](../../generated/evidence/parallel_gripper/20261013_203958_955846/visual_mid.png) |
| 闭合 | 2.00042 mm | 两指平行靠近，未见明显连接脱离；[截图](../../generated/evidence/parallel_gripper/20261013_203958_955846/visual_closed.png) |
| Reset | 87.99959 mm | 恢复打开姿态，连杆同步恢复；[截图](../../generated/evidence/parallel_gripper/20261013_203958_955846/visual_reset.png) |

逐张查看以上斜视截图，未见明显连杆悬空、结构脱离或穿插突变。左右端点基本镜像对称；视角及壳体遮挡使部分连接区不可见，此结论不代表全视角逐三角形无相交证明。连杆仍采用允许的近似视觉缩放/转动，不是原 G1 完整连杆动画。

每个状态的连杆端点均与左右各自实际 `joint_pos` 计算位置一致（检查容差 `1e-8 m`）；源码在 `robot.update()` 后读取实测关节位置，不读取目标 `g_cmd` 来生成动画。全部采样的最大左右位移差为 0.010964 mm，最大夹面相对角约 0.00000237°；三个开度及 Reset 的稳态左右位移差均小于 0.000363 mm。

物理隔离 [静态比较](../../generated/evidence/parallel_gripper/20261013_203958_955846/static_check.json) 通过：添加装饰前的 102 个 Prim，其类型、启用状态、API、属性、关系均不变，只新增 5 个纯视觉 Prim。全机器人仍为 9 刚体、8 Joint/DOF、14 个启用 Collision Prim，夹爪仍为两个 Prismatic Joint、一个主 Drive 和原同步约束。运行时读值仍为主侧 stiffness 2000 N/m、damping 30 N·s/m、maxForce 10 N，从侧 Drive 为零；双侧速度限位 0.05 m/s、位移范围 0–0.043 m。质量、惯量、碰撞体、摩擦及公共控制参数均未调整。

[21 个受保护文件 hash](../../generated/evidence/parallel_gripper/20261013_203958_955846/protected_files.json) 与本轮开始一致，包括新旧资产、夹爪配置/控制、`COMMAND.md` 和 `代办.md`。本轮实际仅修改诊断脚本和本报告，证据放入已忽略的 `generated/evidence/`；`git diff --check` 通过，未暂存、commit 或 tag。

本次 PASS 仅覆盖自由空间装饰视觉及 Reset、物理隔离检查。第 5 节原有物理接触/抓取验收保持独立，没有在本轮重跑碰撞、抓取、完整 Mission、CPU/CUDA 双端回归、旧 G1 Beta3、50 cm 场景完整实验或 PPO。历史 NOT RUN 和失败记录保留，不改写成 PASS。

## 11. 装饰连杆碰撞覆盖审计：存在漏覆盖，保留纯视觉

使用 `tools/diagnostics/audit_gripper_visual_coverage.py` 离线读取正式 USD：夹爪基座 `xarm_link6/collisions` 的 end_tool、相机支架与 base_link 三个网格，两侧 `parallel_shape`，以及装饰连杆在打开/中间/闭合的实际变换。指爪 Visual 与原有凸包 Collider 使用相同原始网格及对齐变换；没有新增重复 Collider，基座可能存在凸包填平凹槽的保守覆盖，本轮未重新烘焙或缩减原碰撞。

结果见 [数值证据](../../generated/evidence/gripper_visual_coverage/report.json) 与 [YZ 投影图](../../generated/evidence/gripper_visual_coverage/coverage_yz.png)。检测采用归一化凸包半空间，不以 AABB 重叠判定碰撞。为避免低估已有覆盖，将基座所有 Collision Mesh 合成一个更大的凸包；仍在此凸包与两指凸包并集外的装饰网格顶点，可以证明几何漏覆盖。内部点不能反证实际 PhysX 已覆盖，图中投影重叠也不能作为三维碰撞证据；未计入 PhysX contact offset，未测接触力。

| 开度 | 每侧 218 个唯一顶点中位于保守外包之外（>0.1 mm） | 最明显顶点到已有碰撞外包并集的距离下界 |
|---|---:|---:|
| 打开 | 28 | 20.96 mm |
| 中间 | 28 | 20.42 mm |
| 闭合 | 14 | 左 6.72 / 右 6.73 mm |

这不是可忽略的完全重合装饰：外侧连接臂可能先接触侧方物体，倾斜接近桌面时也可能出现可见穿透。若只有纯视觉区域相交，现有 ContactSafety 不会因此获得接触事件，Safety-1/2A 原角色语义保持不变。顶点数量比例不等于表面积比例，三态审计也不等于全行程连续认证。

本轮没有增加 Collision Proxy。原因是该视觉连杆跨接固定基座和移动手指，姿态及长度均变化：基座固定代理的全轨迹外包会在闭合时留下打开状态的侧向突出；手指固定代理的全轨迹外包会在闭合时进入两指间区域。它们可能引入无可见结构对应的提前接触并影响已有抓取路径。直接启用动态 Visual 的 Collision 或每帧移动碰撞体又违反本轮物理隔离要求。局部小代理不能解决已证明的主要变形桥接区域，故不为形式上的覆盖增加额外接触。

最终保留基座原碰撞、两指原凸包和纯视觉连杆，并明确保留上述漏碰限制；不能宣称全 G1 可见外形已有碰撞保护。若下一阶段要求该区域可靠接触，应先选择固定在现有刚体上的、与碰撞代理一致的简化外观，再单独评估抓取通道及定向接触。此项本轮未实施，不调整机构、Drive、行程、控制或安全规则。复用第 10 节三开度视觉证据，本轮仅补离线几何检查，未新增碰撞/抓取仿真。

2026-10-14 目录修正与 B1 收尾时再次核对：上述审计脚本、JSON 和投影图均存在，正式夹爪资产、配置及 `gripper_visuals.py` hash 与收尾开始时一致。直接复用本节覆盖审计及第 10 节视觉证据，不重复运行几何/接触/抓取测试，没有增加 Collision Proxy。状态为“覆盖审计完成、漏碰限制仍保留”，不是“全外观碰撞修复 PASS”。本轮轮子模块目录迁移及 Reset 接入不改变夹爪两个 Prismatic Joint、主 Drive、同步约束、原夹指碰撞或安全语义；保护记录见 [B1 静态检查](../../generated/evidence/wheel_visuals/20261014_090917_456819/static_checks.json)。
