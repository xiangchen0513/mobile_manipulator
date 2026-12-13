# Mobile Manipulator Simulation Infrastructure v1.0

发布审计日期：2026-10-03。Git base commit：`af1fc75efba658c8c8bb6460225dcbccd8ad1611`。计划 Git tag：`v1.0.0`；当前审计 **C3.11 PASS / READY FOR v1.0.0 TAG**；尚未执行 release commit/tag，等待用户确认。

## Scope

v1.0 是移动机械臂仿真基础设施，用于仿真开发、人工探索与 RL-ready state/action interface。包含稳定的 robot、scene、Camera、teleop、contact/safety、device/config 和正式 regression 示例。它不是完整论文、完整自主抓取、RL 或最终 Sim2Real 系统。

## Platform

Isaac Sim 4.5、Isaac Lab 2.1.1、Ubuntu 22.04.5。当前开发机为 Lenovo Legion Y7000P 2020、i7-10875H、约16GB RAM、RTX2060 Laptop 6GB VRAM；无 swap。服务器目标为实验室3070Ti 8GB或3090 24GB，尚未连接或实机 benchmark。

## Robot

自定义麦克纳姆底盘、xArm6、G1 geometry 的 Gripper（G2 functional/kinematic surrogate）。正式 USD 为 `assets/mobile_manipulator_v02_collisionfix.usd` 及全部关联层。本轮没有删除、重导出或修改 USD、Xacro、mass/inertia、actuator、mimic、joint limits、friction、collision、solver、dt 或视觉基线。

Frozen Common Actions：

- Base：`[vx,vy,wz]`，body frame，m/s、m/s、rad/s。
- Arm：`q_cmd[6]`，absolute rad，xarm_joint1…6。
- Gripper：`g_cmd∈[0,1]`，0 closed、1 open。

GUI、FK/DLS 和 Mission 现在读取 `description/runtime/` 中的只读小型参考，路径集中在 `project_paths.py`，不再依赖历史 generated 原件。34个 joint 的属性/子节点和17个合并 frame 保持；32组FK/rotation/Jacobian对照误差为零。遮挡参考只保留成功C2 trial被实际使用的几何字段，原完整证据进入归档；不增加 planner 或 PhysX pose 写入。

## Scenes

`tabletop40`、`occlusion40`、`tabletop40_wide`、`occlusion40_wide` 仍由同一 named configuration / shared builder 提供。桌面高0.40m、普通/wide宽0.80/1.60m，5cm/0.10kg dynamic target，static occluder、材料和初始pose不变。Wide central-region字段只是metadata，不构成 reward、action limit 或任意构型安全保证。

## Camera

Global profile `sim_default` 保持历史兼容；推荐任务 profile 为 `real_intrinsics`；`real_extrinsics_candidate` 仅诊断候选，未验证。640×480、30Hz、metric optical Z-depth、mount、K和无人工sensor noise的基线不变。

真实腕部硬件统一描述为 **Intel RealSense D435/D435i（实物型号待确认，当前仅使用RGB-D功能）**。USD/source中的D435i frames不证明实物型号，D435i IMU当前 UNUSED / DEFERRED。没有因此改变SimCamera或real_intrinsics。

## Teleoperation

原Base键位、M及Shift mapping不变。Arm使用Numpad独立输入，S仅切XYZ/RPY，Num5是Arm-only recover/hold，Num0/Num.分别g=0/1，R仍whole-scene reset。

XYZ：Num8/2=±X、Num4/6=±Y、Num9/3=±Z，orientation hold。RPY：Num8/2=±Pitch、Num4/6=±Yaw、Num9/3=±Roll，position hold。frame为当前xarm_link_base；增量 quaternion/rotation matrix 左乘，没有内部累计Euler。held-state按physics dt积分，多轴速度norm limit，DLS结果仍走绝对q backend。

永久默认linear=0.10m/s、angular=30deg/s；CLI可分别覆盖。完整精细操作回归使用0.03m/s、10deg/s，默认短时smoke另行记录，不将较慢验收冒充较快默认验收。

## Collision / Safety

manual_safe：pre-contact slowdown，首次真实接触零planar velocity，过滤worsening normal，允许tangent及retreat。task：无pre-contact slowdown，真实first-contact observation/filter，允许retreat。legacy保留历史固定table-front guard。Arm unsafe table/leg/occluder contact清held→actual-q hold→latch→Num5；合法finger↔target不触发Arm stop。

CPU callbacks与GPU PhysX contact tensor→显式host readback共用现有分类/安全语义。GPU合并body路径是representative，四轮support通过真实contact点/端点与wheel OBB唯一匹配，不宣称GPU API提供精确collider handle。当前单机器人host readback不是未来并行RL rollout实现。

C3.10额外manual_safe历史总位移 `3.9116527mm > 3mm` FAIL 原样保留。C3.10.1 CPU15+CUDA15例得出PASS-B metric mismatch：CUDA历史total≈3.912mm，tangent≈3.823mm，normal≈0.828mm；applied危险法向被抑制，reported separation保持正值，retreat成功。全零请求也存在约0.83–0.85mm残余root漂移及间隙减小。3mm只作informational/history，不提升为核心安全接受条件，也没有改为4/5mm。Physical normal-motion numeric threshold仍NOT FROZEN，不宣称完整mesh penetration proof或持续hard push验证。

## Device

标准--device支持cpu/cuda/cuda:N，来源CLI→SimulationCfg→robot/sensor→DLS/command tensor，不硬编码GPU0。Laptop GUI、Camera preview、manual teleop与scene development推荐显式cpu；**CPU physics≠CPU-only rendering**，RTX仍使用GPU。

C3.10存在CUDA+Camera自动smoke PASS；用户真实CUDA+GUI+Camera曾严重卡顿/视觉异常，资源压力假说尚未证明为OOM。C3.10.1 headless/no-Camera cuda:0轻量语义审计稳定（VRAM peak2416/6144MiB），所以本机GPU并非完全不可用。这两类事实同时保留，Laptop CUDA GUI+Camera不作为v1.0 release gate。

未来服务器CUDA训练：simulation、tensors、policy同cuda:N；双GPU优先每GPU独立process。当前没有RL、distributed training或physics/policy跨GPU拆分。

## Regression

正式最终结果：**CPU release regression PASS，Mission01/02/03 PASS，CUDA lightweight regression PASS**。每次在宿主进程空间确认前一实例退出后再启动下一实例。

| 检查 | Device / workload | 实际结果 |
| --- | --- | --- |
| 四个 named scene / articulation | CPU；occlusion40_wide带Camera，其余独立短时smoke | PASS |
| Base原键位/M、XYZ六方向+斜向、RPY六方向+多轴、S、Gripper、Num5、R | CPU GUI + real_intrinsics preview；自动事件与用户实体反馈分开记录 | PASS；用户“全部正常，reset 和 Camera 正常” |
| CLI home / observation / gripper 0/1 | CPU现有runtime queue及后端 | PASS |
| XYZ tracking | 0.03m/s、1s | 六轴实际绝对位移约30.07–30.37mm；斜向X/Y各21.3mm |
| RPY tracking / position hold | 10deg/s、1s | 单轴实际约10.01–10.03deg；最大position drift 0.270mm |
| Mode switch / IK safety | CPU现有DLS | 无command jump；真实joint-limit reject、finite/shape/limits防护与Num5恢复PASS |
| 当前永久默认速度 | CPU tabletop40安全fixture，无Camera | 0.10m/s、30deg/s短时smoke PASS；0.2s +Y约20.0mm、Yaw约6.0deg |
| Arm unsafe contact | CPU occlusion40_wide + preview，低速0.03m/s | right finger↔Table/Top；gripper_table/slab；first-contact stop、Num5稳定hold PASS，用户确认 |
| Mission01 | CPU正式launch入口；原staging/抓取速度不变 | 真实finger/cube contact、lift、0.5s hold PASS；无fake attachment |
| Mission02 | CPU正式入口 + real_intrinsics preview | 同一真实grasp PASS；436次新frame检查、mount与RGB/metric depth PASS |
| Mission03 | CPU正式入口 + real_intrinsics preview | occlusion40 PASS；目标/遮挡几何与direct corridor BLOCKED检查PASS；不执行抓取 |
| manual_safe / task | CPU headless、无Camera | normal/diagonal contact、命令法向过滤及retreat PASS；manual另含historical case |
| Base/Arm q/XYZ/RPY DLS/Gripper/contact/reset | cuda:0 headless、无Camera | PASS；robot与DLS均cuda:0，GPU contact tensors，四轮support；无device mismatch |
| manual_safe / task GPU contact | cuda:0 headless、无Camera | 三个manual/两个task case PASS；source=GPU_CONTACT_TENSOR；retreat成功 |
| 稳定性 | 本轮所有正式测试 | 无NaN、crash、PhysX explosion；CUDA无OOM/device/stall guard失败 |

CUDA轻量最终回归VRAM peak=2417/6144MiB，host RAM最小available=1.85GiB。用现有diagnostic单次release sanity，不重跑全部历史Beta；C3.10.1三次重复的完整审计保留于archive及关键summary。本轮未改runtime safety/contact/backend或Foundation参数。task测试显式请求低接触速度，只影响diagnostic，runtime task仍无pre-contact slowdown。

早期精细人工测试使用0.03m/s、10deg/s；用户后续要求辅助操控沿用原默认。之后人工辅助使用Base 0.20m/s、0.40rad/s与Arm 0.10m/s、30deg/s，不临时减速。Mission内部原有巡航/approach速度保持。默认短时smoke与慢速完整测试分别记载，不互相冒充。

最终evidence为 `generated/evidence/v1_0_release/20261003_145748_844750/`：summary、独立runtime logs、关键JSON与少量必要contact trace/resource samples；不采集数百RGB frames。CPU自动报告中physical_keyboard字段仍为当时的pending，独立manual_feedback.json与manual_arm_contact.json记录随后用户实体确认，未改写原自动报告。

## Repository Cleanup

清理前repository apparent size：837.698MiB，generated：725.470MiB。清理后repository：127.47MiB，generated：15.74MiB；减少710.22MiB（84.78%），generated减少709.73MiB（97.83%）。最终release evidence：9.46MiB（目标<20MiB）。资产107.84MiB保持，仓库外archive独立占229.228MiB。

仓库外archive basename：`mobile_manipulator_pre_v1.0_generated_20261003.tar.zst`，size=229.228MiB，SHA-256：

```text
352d156b6d46bba181c1c6207d1b5458a6d86ef8151f53b834e9bf29d4e7159c
```

验证PASS：2,419个非cache历史文件逐项校验tar成员长度及SHA-256，包含KEEP报告的完整备份；随后才删除ARCHIVE原件。旁有manifest、archive SHA256和verification JSON。历史FAIL并未丢弃，Beta重要问题已有DEVELOPMENT_HISTORY，C3.10/C3.10.1结论见本页及COLLISION_WORKSPACE。

保留少量关键summary与可重建model diagnostic输入，不机械KEEP全部历史JSON。未跟踪Python caches及空generated目录按已保存plan删除。正式Mission、独立diagnostics、分析源码和全部assets保守KEEP，无正式source删除。两份早期tracked generated报告在归档后经用户明确授权git rm --cached；只改变当前index，不改写历史，本地KEEP文件仍在。

.gitignore覆盖generated、Python/pytest cache、local logs、IDE/OS临时文件，不ignore source/docs/config/tests/tools。assets沿用既有ignored build-output策略，迁移/部署需携带完整资产目录；本轮不是自包含资产packaging。

### 历史 generated 脚本

正式 launch/package/tools/tests 源码没有删除。generated 内下列15份临时开发脚本已随完整历史raw evidence归档并验证，随后移出工作树；全部无正式import/入口或文档引用，独立历史内容仍可按manifest恢复，不属于DELETE类源码：

- `generated/beta3/beta3_arm_ux.py`：归档保留该阶段独立开发/采集或分析脚本。
- `generated/beta3/beta3_audit.py`：归档保留该阶段独立开发/采集或分析脚本。
- `generated/beta3/beta3_long_audit.py`：归档保留该阶段独立开发/采集或分析脚本。
- `generated/beta3_finalization/measure_surrogate.py`：归档保留该阶段独立开发/采集或分析脚本。
- `generated/beta3_finalization/server_checks.py`：归档保留该阶段独立开发/采集或分析脚本。
- `generated/beta3_finalization/verify_postprocess.py`：归档保留该阶段独立开发/采集或分析脚本。
- `generated/beta3b/analyze_results.py`：归档保留该阶段独立开发/采集或分析脚本。
- `generated/beta3c/analyze_run.py`：归档保留该阶段独立开发/采集或分析脚本。
- `generated/beta3c/summarize_characterization.py`：归档保留该阶段独立开发/采集或分析脚本。
- `generated/evidence/visual_environment/c25/audit_capture.py`：归档保留该阶段独立开发/采集或分析脚本。
- `generated/gripper_official_comparison/compare_mesh_bounds.py`：归档保留该阶段独立开发/采集或分析脚本。
- `generated/gripper_official_comparison/compare_sources.py`：归档保留该阶段独立开发/采集或分析脚本。
- `generated/keyboard_input_compat/keyboard_before.py`：归档保留该阶段独立开发/采集或分析脚本。
- `generated/runtime_command_validation/check_runtime_pure.py`：归档保留该阶段独立开发/采集或分析脚本。
- `generated/runtime_command_validation/runtime_gui_validation.py`：归档保留该阶段独立开发/采集或分析脚本。

## Known Limitations

- General arm self-collision未验证，仍DEFERRED。
- 真实Camera D435/D435i型号待确认；IMU未使用，真实外参candidate未验证。
- Laptop CUDA GUI+Camera资源问题未解决；未调renderer/Camera quality/driver/swap。
- 真实base物理max/deadzone/lag未辨识；仿真nominal bounds不是实机极限。
- G1 geometry仅作为G2 surrogate；真实G2抓取接触精度未验证。
- Num5只恢复输入/hold，不自动retreat；仍active的unsafe contact会再次停止新jog。
- 正normal command被过滤不等于root完全静止；reported separation只为proxy，physical motion threshold未冻结。
- 资产仍是模型流水线输出；仓库Git clone本身不包含ignored USD，部署需携带相依资产或使用既有导出流程。
- 没有RL、自动reposition、自动viewpoint或通用automatic grasp planner；Ground-truth Mission仅固定工程回归。

## Deferred

C4、RL/reward/final observation/policy/action redesign、domain randomization、general self-collision、MoveIt/cuRobo、Sim2Real training、server full-load benchmark、distributed/multi-GPU RL、renderer device selection/optimization、swap/performance tuning。下一阶段须由用户另行授权；本轮不自动commit/tag。

## Git

`git diff --check` 最终通过。修改仅为本轮文档、运行参考路径、诊断与ignore整理；两份generated报告的index删除经用户明确授权，其余未自动stage。release commit/tag = NOT EXECUTED。等待用户确认后再进行 release commit 和 v1.0.0 tag。
