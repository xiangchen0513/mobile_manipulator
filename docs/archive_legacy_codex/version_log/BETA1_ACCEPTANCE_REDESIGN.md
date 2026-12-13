# Beta1 acceptance redesign for nonzero arm home

日期：2026-09-27。范围：platform-level simulation acceptance；不调整机器人、控制器或执行器。

## 1. Why redesign was required

旧 beta1 把 startup 的全时段最大偏差与 zero-home alpha reference 比较，一旦超出就停止后四阶段。当前 nonzero home 的 joint3 峰值约2.9064°，但约0.25秒后误差持续低于0.2°；旧 FAIL 没有区分落地瞬态与持续 hold error。

前置证据：[nonzero-home diagnostic](BETA1_NONZERO_HOME_DIAGNOSTIC.md)、[joint velocity audit](JOINT_VELOCITY_DIAGNOSTIC.md)。本轮不重做这两项诊断，不修改其脚本或报告。

## 2. Old gate provenance and stage audit

历史 joint3 gate：`0.4421402912° × 2 + 0.5° = 1.3842805824°`。它来自 alpha zero-home 最大偏差，属于同构型行为回归参考；不是官方xArm精度、机械安全极限或最终抓取要求。

五个真实阶段及顺序保持不变，每个阶段600步/5秒，dt=1/120秒：

| Stage | Target |
| --- | --- |
| `hold` | configured home |
| `single_joint` | home + joint1 0.15 rad |
| `reverse` | home − joint1 0.15 rad；相对前一target的step为−0.30 rad |
| `multi_joint` | home + `[0.05,-0.10,-0.10,0.05,0.05,-0.05]` rad |
| `return_home` | configured home |

旧路径：`beta1_metrics.summarize` 产生安全flags、wheel support和tracking gate；hold另要求max deviation<5°，dynamic要求最后1秒mean error<0.04 rad、final error<0.05 rad、range<0.04 rad。`test_arm_position_control.run_phase` 又对hold施加alpha gate、对dynamic施加15 mm arm-ground clearance gate。任一phase FAIL立即停止；summarizer最终结合全日志、hash及五阶段完成状态输出acceptance。

原有overshoot、1° band settling time一直是记录指标，不是独立overshoot hard gate。本轮保留这些指标和所有命令，没有事后为7.52° overshoot添加/调高门限。

下游审计：beta2使用 `beta1_metrics.WHEELS/log_diagnostics`，不消费新的home envelope，也不要求beta1的历史alpha comparison为true。beta2 runner保护beta1 test/config/acceptance hash，运行时以本轮完成后的文件为新起点。GUI不读取beta1 acceptance。

## 3. Acceptance Design Summary（正式运行前冻结）

设计先写入 [ACCEPTANCE_DESIGN_SUMMARY.md](../../generated/beta1_acceptance_redesign/ACCEPTANCE_DESIGN_SUMMARY.md)，再修改正式代码。三次基线之后、完整五阶段之前冻结所有新增参数。实际执行后没有调整门限。

| Phase / layer | Metric / gate | 来源与PASS含义 |
| --- | --- | --- |
| Initialization | configured q/readback/qd=0/target一致 | 现有 `apply_configured_arm_initial_state`，atol=rtol=1e−6不变；证明正确施加状态 |
| Safety，所有阶段 | finite、joint limits、root stability、wheel support、无arm-ground contact、clearance>15 mm | 原有flags/几何筛查；15 mm从原dynamic沿用到hold；不是由2.9°反推 |
| Startup / settling | 自动position-based window，home确认时间≤2.5 s | 当前构型重复基线+回归余量；峰值本身不作为通用精度FAIL |
| Settled home hold | final1s六轴mean/max/RMS/range/FD均合格 | frozen current-home nominal envelope；不是实车/任务精度 |
| Dynamic stages | 原tracking门限保留，加position-based sustained settlement | 命令跟踪和最终停止能力；overshoot继续报告 |
| Return home | target等于当前配置，home settlement/envelope与初始hold相同；仍保留旧dynamic gate | 验证回到同一home后重新稳定 |
| Final acceptance | 五阶段全通过、init正确、hash一致、日志无物理错误及原有actuator/limit warning | 仅当前配置和这些命令的platform仿真验收 |
| Historical reference | alpha comparison及启动peak完整保留 | `alpha_behavior_gate=false`可以与v2 PASS同时存在，其role明确是historical |

原安全flags完全保留：NaN/Inf、roll/pitch>45°、最后1秒XY drift>0.02 m、rotation>3°、z range>0.02 m、wheel bottom<−0.02 m、joint超limit±0.002 rad、final root z>0.15 m；wheel support仍要求原有接触比例/轮底高度条件。预先joint-space路径ground screen>20 mm和target离limit至少0.05 rad也未改变。这些是既有工程保护，不宣称为机器人安全认证。

## 4. Settling definition

对每个完成的0.5秒滑窗，同时检查所有六轴：

1. 窗内全部 `abs(q-target)` 在error band内。
2. `max(q)-min(q)` 不超过position range limit。
3. 未滤波 `(q[n]-q[n-1])/dt` 的max abs不超过FD limit。

从全phase历史选择最早的**完成窗口**，要求它及之后所有完成窗口均合格，直到phase结束。分别报告window start与confirmation time；不是固定丢弃前0.25秒，也不声称有限5秒观测能证明永远稳定。晚发振荡、持续漂移、无法停稳都可以失败，不要求underdamped transient逐帧单调下降。

home必须在2.5秒前确认，dynamic必须在最终1秒测量区间开始前（4秒）确认。final1s仍独立计算performance，不能靠很短的偶然窗口PASS。

raw PhysX qd不参与静止/settling gate。它仍记录在 `raw_physx_joint_vel`；旧`dq`、`max_abs_velocity_rad_s`、`max_joint_velocity_rad_s`保留为明确标注的兼容别名。NaN检查仍可覆盖raw qd，但不会用其非零幅值判定未静止。新增NPZ position difference含独立time数组，长度600，对应601个q样本的区间速度。

## 5. Threshold provenance and repeatability

### 5.1 三次未修改的current-home baseline

直接运行原 `tests/test_arm_position_control.py --headless --hold-only` 三次，每次独立SimulationApp，输出归档到 `generated/beta1_acceptance_redesign/repeat_1..3/`。每次仍按旧gate FAIL，未篡改结果；Kit可能返回OS exit0，因此以phase JSON/summary/failure marker为准。

beta1原有ground路径保持不变（未改成beta2 planar_support）。此举保证比较的是同一scene；不应将本轮写成ground/friction迁移。没有改home、drive、dt或drop placement。

| Joint3 baseline | 三次结果（均一致） |
| --- | ---: |
| startup peak | 2.9064376° |
| peak time | 0.1166667 s |
| final1s mean abs error | 0.0674282255° |
| final1s max abs error | 0.0674669011° |
| final1s RMS error | 0.0674282272° |
| final1s position range | 0.0000811085° |
| 新定义全六轴settling confirmation | 1.1916667 s |

q/qd轨迹逐元素完全一致，run-to-run variation=0；只声明当前机器、版本和设置下的重复性。raw证据和六轴统计见 [repeatability.json](../../generated/beta1_acceptance_redesign/repeatability.json)。

### 5.2 Frozen current-home regression envelope

每个joint单独取三次final1s统计的最坏值B，正式源码中冻结为测量reference。它不是第二份home配置；home仍只来自ARM_CONTROL_CFG。阈值函数不会读取当前运行数据来自动放宽：

- mean / RMS error limit：`2B + 0.05°`。
- max error / settling band：`2B + 0.10°`。
- position range：`max(3B_range, 0.05°)`。
- position FD max：`max(3B_FDmax, 0.10°/s)`。
- home确认期限：`ceil_to_0.5s(max(1s, 2×B_confirmation)) = 2.5s`。

性质全部是 **simulation regression / engineering gate**。×2是冻结性能的明确回归余量，×3给运动量噪声留余量。0.05°是工程分辨率（旧1°报告band的1/20），给近零baseline一个非零地板；max允许两倍该分辨率，FD地板是0.05°/0.5s。它们不是统计置信区间，也不是xArm手册指标。deadline给基线约两倍响应预算并按dwell粒度取整，不是用0.25秒反推0.26秒。

| Joint | mean limit ° | max/band ° | RMS limit ° | range ° | FD max °/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.050093 | 0.100154 | 0.050095 | 0.05 | 0.10 |
| 2 | 0.141177 | 0.191374 | 0.141177 | 0.05 | 0.10 |
| 3 | 0.184856 | 0.234934 | 0.184856 | 0.05 | 0.10 |
| 4 | 0.085583 | 0.135836 | 0.085583 | 0.05 | 0.10 |
| 5 | 0.253620 | 0.304018 | 0.253621 | 0.05 | 0.10 |
| 6 | 0.050412 | 0.100531 | 0.050413 | 0.05 | 0.10 |

reference绑定arm config、asset assembly、正式USD的SHA256及dt；这些上下文变化时拒绝静默沿用reference，要求审核后重新baseline。跨机器/Isaac版本仍应人工复核，不能把当前三次确定性推广为所有平台。

### 5.3 Dynamic threshold

原门限严格保留：mean<0.04 rad、final error<0.05 rad、final1s range<0.04 rad。新增settlement沿用0.05 rad作为error band、0.04 rad作为range，FD≤0.04 rad/s来自既有0.04 rad/1s motion budget；最后1秒max error也须≤0.05 rad。确认deadline=5−1=4秒，保证最后1秒属于稳定测量区间。这是工程门限，不是从本轮dynamic结果拟合。

return-home使用更严格的home envelope，同时保留原dynamic tracking判定。没有建立新overshoot hard gate；暂时没有任务所需的接近障碍物精度/响应规范。

## 6. Implementation and full beta1 result

新增纯NumPy helper `tests/support/beta1_acceptance.py`，只负责指标、冻结reference和判定；不包含controller。原metrics算法和动态门限不变，只增加raw velocity命名；test将旧hold gate降为reference并接入v2；summarizer新增字段同时保留旧字段。

schema v2增加 `initialization`、`startup_transient`、`settled_hold`、`dynamic_tracking`、`return_home`、`historical_reference`，phase内增加`acceptance_v2`。旧1° settling字段仍是历史metric，当前正式settling在`position_response.settling`。`alpha_behavior_gate=false`保留且附role，不再被误当作当前PASS前提。

单元验证覆盖：可收敛大瞬态、常值偏差、持续振荡、漂移、晚发越界、迟到settling、样本不足、NaN、dynamic tracking failure。三次baseline均通过冻结后的position gates，reference源码与归档统计逐项一致。

正式第四次运行执行全部五阶段：

| Stage | Result | Settling confirmation s | 最差final1s mean error ° | 最大overshoot ° / joint |
| --- | --- | ---: | ---: | --- |
| Initialization | PASS | — | readback max2.43e−8 rad；qd=0 | — |
| hold：startup安全 / settling / settled hold | PASS / PASS / PASS | 1.191667 | 0.101810，joint5 | 无command step |
| single_joint | PASS | 0.758333 | 0.101851，joint5 | 0.797506，joint1 |
| reverse | PASS | 0.808333 | 0.101854，joint5 | 0.873749，joint1 |
| multi_joint | PASS | 0.891667 | 0.111781，joint5 | 1.039834，joint3 |
| return_home | PASS | 1.375000 | 0.101837，joint5 | **7.521369，joint3** |

hold的window start=0.691667 s，confirmation=1.191667 s。该时间比仅检查error<0.2°的约0.25秒更晚，因为新规则额外要求低运动量及完整dwell。initial hold q轨迹与未修改基线逐元素相同；PASS变化完全来自验收语义，不是调参。

完整五阶段：无NaN/Inf、joint-limit violation、arm-ground contact、tip、sustained root drift、persistent bouncing；四轮最终support满足原gate。最大roll≈0.111987°、pitch≈0.582020°；最小arm mesh ground clearance≈0.211716 m。无PhysX Error/Fatal、actuator/limit warning。

原beta1 ground路径仍产生已知 `getMaterialFromInternalFaceIndex` warnings；另有Kit Documents目录创建Error。它们与旧运行同类，本轮没有过滤掉原始日志，也不宣称日志完全无Error。

最差steady mean为multi_joint的joint5：mean/max/RMS≈0.111781/0.111926/0.111781°。return_home的joint3 **7.5214° overshoot必须保留为限制**：它没有违反现有limit/contact/stability门限，且随后满足同一home envelope，所以当前platform gate PASS；这不代表overshoot适合未来近障碍物操作或抓取。没有为了绿灯隐去或重新定义overshoot。

正式 [beta1_acceptance.json](../../generated/beta1_acceptance.json) 为 `pass_test=true`。含当前精确home/config source、初始化verification、reference上下文和验收源码hash；旧FAIL快照保存在 `generated/beta1_acceptance_redesign/previous/`。

## 7. Regression result

beta2使用原入口、原gate，十项独立初始化全部PASS：zero、±x、±y、±yaw、body_forward_90、combined、clamp；`beta2_acceptance.pass_test=true`，protected hashes检查通过。结果位于 `generated/beta1_acceptance_redesign/beta2/`，没有修改beta2代码或门限。

GUI首次smoke在末段turn_to_90失败：约22°后requested command已清零，平均yaw速度因此低于0.4 rad/s。失败数据和日志保留为 `gui_smoke_first_result.json` / `gui_smoke.log`。既有键盘层会在focus/stop/release等事件时清零，但首次日志不足以确定具体触发事件，不能将其写成已证实的focus故障或physics failure。

不修改GUI，原脚本加既有 `--debug-input` 复测通过：2936 physics steps，`passed=true`、`reset_pass=true`、`body_frame_90_pass=true`；enum/string、movement、Shift、六个调速键、stop、nonzero home和reset均通过。90°后body+x产生world+y约0.401655 m，world+x约0.000972 m。复测日志为 `gui_smoke_retry.log`，末尾为正常Simulation App shutdown，无traceback、PhysX Error/Fatal。额度中断后于2026-09-28只读取已保存结果确认完整，没有重跑；原PTY退出码已不可取，正常关闭由日志及用户观察佐证。

GUI仍有Kit/RTX目录和渲染相关非物理日志，完整分类见 `generated/beta1_acceptance_redesign/final_verification.json`。首次失败不会因复测PASS而删除。GUI稳定性没有被此次acceptance代码修改“修复”；仅证明原样复测的完整smoke通过。

## 8. Remaining limitations

- PASS只代表当前nonzero home和这些固定目标下的平台仿真验收，不代表Sim/Real动态一致或最终抓取精度。
- startup峰值2.9064°仍超过historical1.3843°；该事实没有删除。
- raw TGS joint_vel的数值语义不变；本轮没有filter、qd clamp或物理修补。
- 新envelope是有限的同构型回归基线。future home/asset/任务要求变化须重新审核，不能自动校准到新的测试结果。
- 本轮没有actuator retuning、碰撞/physics修改、G2、camera、RL或adapter实现。

> v1.0 历史证据政策：本文旧 generated 路径对应的 raw output 已在仓库外 pre-v1.0 archive 保留，可按 manifest 原路径查找；归档 SHA-256 与保留结论见 [V1_0_RELEASE.md](V1_0_RELEASE.md)。
