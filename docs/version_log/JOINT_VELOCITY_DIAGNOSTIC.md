# Joint velocity semantics audit

日期：2026-09-27。组件根：`MOBILE_MANIPULATOR_ROOT = ~/isaac/projects/mobile_manipulator`。

## 1. 问题、结论与边界

调查 nonzero-home hold 中 joint3 的 position 几乎不动、reported velocity 却约 −0.13 rad/s 的原因。结论分类为 **F：PhysX TGS 的数值速度状态**。它不是每个完整 physics frame 内的平均位置变化率；当前 TGS 外力施加方式允许帧末位置重复、帧末速度非零。不能将这个结果解释为机械臂真的持续以 −0.13 rad/s 转动。

已实测排除：漏 `robot.update(dt)`、q/qd 跨帧混读、sleep 保留旧速度、关节顺序/单位错误、NumPy 引用复用，以及 target 漂移。当前正式 loop 不需要为此增加或调整 update 调用。本轮不更改任何正式控制、配置、物理或验收。

完整解释依据是本地数据通路审计、原场景 600 steps / 5 s 的复现，以及 NVIDIA 对 TGS steady-state velocity discrepancy 的官方说明。未测量求解器内部每个子步，也没有通过修改 solver flag/iteration/gravity 做干预实验；不声称已分解出 −0.130004 的逐项力矩来源。

## 2. Isaac Lab / PhysX joint state semantics

本地 Isaac Lab 源码根为 `/home/xiangchen/isaac/IsaacLab`，仓库 VERSION 为 2.1.1，commit `90b79bb2d44feb8d833f260f2bf37da3487180ba`。

| 文件（相对 IsaacLab 根） | 类/函数 | 实际行为 |
| --- | --- | --- |
| `source/isaaclab/isaaclab/assets/articulation/articulation_data.py` | `ArticulationData.joint_pos`，约661行 | 调用 PhysX view `get_dof_positions()`，以 simulation timestamp 管理 lazy cache |
| 同上 | `ArticulationData.joint_vel`，约670行 | 调用 `get_dof_velocities()`；不是 target、actuator estimate 或 position finite difference |
| 同上 | `update(dt)`、`joint_acc` | 推进 `_sim_timestamp`；主动刷新加速度，后者会读取 joint_vel 并由 velocity 差分计算 acceleration |
| `source/isaaclab/isaaclab/utils/buffers/timestamped_buffer.py` | `TimestampedBuffer` | 初始 timestamp = −1；缓存时间戳落后于 simulation timestamp 时刷新 |
| `source/isaaclab/isaaclab/assets/articulation/articulation.py` | `Articulation.update` | 委托 `self._data.update(dt)` |
| 同上 | `write_data_to_sim` | 应用 actuator model，并将 effort/position/velocity targets 写入 PhysX |
| `scripts/tutorials/01_assets/run_articulation.py` | `run_simulator`，约112–118行 | 官方 standalone 顺序：write → sim.step → robot.update |

本地底层 wrapper：

```text
/home/xiangchen/miniconda3/envs/env_isaaclab/lib/python3.10/site-packages/isaacsim/
  extsPhysics/omni.physics.tensors/omni/physics/tensors/impl/api.py
```

`ArticulationView.get_dof_positions()`（约1379行）和 `get_dof_velocities()`（约1408行）分别调用 `_backend.get_dof_positions` / `_backend.get_dof_velocities`。wrapper 返回可复用的 float32 tensor；再次调用 getter 可覆盖其内容。Lab 缓存直接引用这些 tensor，因此不能靠直接 PhysX getter 的意外 alias 刷新代替 `robot.update`。

该文件 docstring 明确 rotational DOF position 为 **rad**、velocity 为 **rad/s**，区别于 USD angular attributes 的 degree / degree-per-second。USD drive 系数转换不改变这两个 runtime state 的单位。

`sim.step()` 自身不会推进这个 standalone robot 的 Lab data timestamp。只有 `robot.update(dt)` 后，q 的下次读取才会按新 timestamp 刷新；qd 会在 update 触发 joint_acc 时刷新。`update(0.0)` 不能替代 physics step 后的 `update(dt)`。

## 3. 当前项目真实时序

### 3.1 上轮 hold diagnostic

[`diagnose_arm_hold_response.py`](../../tools/diagnostics/diagnose_arm_hold_response.py) 初始化沿用：

```text
sim.reset → robot.update(DT)
→ preserve non-arm target buffers
→ apply_configured_arm_initial_state
  → write_joint_state_to_sim(q_init, qd=0)
  → PhysX state readback / verify
  → set configured position and zero velocity target / write_data_to_sim
→ initial sample (t=0)
```

每个 step N：

1. `set_joint_position_target(configured q_init)`。
2. `write_data_to_sim()`。
3. 记录 PhysX target、velocity target、feedforward、actuator effort estimates（step 前）。
4. `sim.step(render=False)`。
5. `robot.update(DT)`。
6. 直接读取 PhysX q、qd，读取 Lab root/body state，复制保存（step 后，同一 state N）。

该脚本的 `arr()` 使用 `detach().cpu().numpy().copy()`；没有记录 live tensor 引用。六轴使用初始化 helper 解析的同一 indices，CPU 同步仿真，没有异步 GPU logging。已有 NPZ 的 q/dq 和本次 after-update q/dq **逐元素完全相同，最大差值均为0**。

### 3.2 正式 beta1 和 initialization helper

[`test_arm_position_control.py`](../../tests/test_arm_position_control.py) 的 `run_phase()` 在阶段开始设置 target，先 sample，然后每步 `write_data_to_sim → sim.step → robot.update(DT) → sample`；sample 从 `robot.data.joint_pos/joint_vel` 复制读取。同样没有遗漏 update。

[`arm_state.py`](../../mobile_manipulator/control/arm_state.py) 只在初始化/reset 显式写 state，不会每帧覆盖 q 或 qd。当前 helper 初始 readback error 仍为约2.43e−8 rad、qd=0。没有重新调查或修改已修复的初始化生命周期。

### 3.3 本次仪器化读取

新诊断 [`diagnose_joint_velocity_semantics.py`](../../tools/diagnostics/diagnose_joint_velocity_semantics.py) 保持相同目标和场景，只增加读取点：

```text
set target → write_data_to_sim → target readback
→ before: Lab q/qd snapshot → timestamps → direct PhysX q/qd snapshot
→ sim.step
→ stepped (尚未 update): 同上
→ robot.update(DT)
→ updated: 同上
→ root/body state snapshot → read-only articulation sleep query
```

每次先复制 Lab，再调用直接 getter，避免直接 getter 覆盖 alias 后掩盖 stale cache。所有保存值均 clone/copy。root/body state 在 after-update 采样；target 在 step 前读取。

| 比较（六轴、全600步） | q 最大差 / rad | qd 最大差 / rad/s |
| --- | ---: | ---: |
| before：Lab vs PhysX | 0 | 0 |
| stepped-before-update：Lab vs PhysX | 0.0170990191 | 2.5634110 |
| after-update：Lab vs PhysX | 0 | 0 |
| stepped Lab vs before Lab | 0 | 0 |

中间读取确实显示旧缓存，这是刻意插入的诊断读取点；正式脚本没有在此读取 observation。更新之后 discrepancy 仍存在，说明不能靠 update 修掉本次 −0.13。

## 4. 实验设置和数据

单次 fresh headless SimulationApp、CPU、dt=1/120 s、600 steps；使用当前 collisionfix asset、当前 nonzero home/drive、初始化 helper、base placement/gravity 和 formal planar support。没有 root velocity 控制，没有固定 base，没有 A/B 物理改动。

运行时 stage 读到：

- solver：TGS；articulation position iterations=32、velocity iterations=1。
- `physxScene:enableExternalForcesEveryIteration=False`。
- `enableStabilization=False`，gravity=9.81 m/s²。
- 1 enabled physical ground，四轮 effective static/dynamic friction=0。
- CPU，同步 scene update，目标全程漂移=0。

这些是读取的实际配置，不是此次 override。完整 stage/drive metadata 见 [run.json](../../generated/joint_velocity_diagnostic/run.json)。

sleep 读取复用本地 `omni.physx.tests/.../PhysicsArticulationRootAPI.py::test_articulation_sleeping` 的模式：`UsdUtils.StageCache` stage id + `PhysicsSchemaTools.sdfPathToInt` articulation root，调用 `get_physx_simulation_interface().is_sleeping()`；不调用 wake_up/put_to_sleep。**600/600次均为 awake**。

输出：

- [trajectory.npz](../../generated/joint_velocity_diagnostic/trajectory.npz)：step/time，三读取点 × Lab/PhysX × 六轴 q/qd，timestamps、target、root/body state、sleep。
- [derived.npz](../../generated/joint_velocity_diagnostic/derived.npz)：对齐时间的 position differences。
- [analysis.json](../../generated/joint_velocity_diagnostic/analysis.json)：六轴所有统计和一致性检查。
- [joint3_velocity_comparison.png](../../generated/joint_velocity_diagnostic/joint3_velocity_comparison.png)：启动与稳态对比。
- [run.log](../../generated/joint_velocity_diagnostic/run.log)：运行日志。

所有 state 数据 finite。无 Python traceback、PhysX Error/Fatal；存在独立的 Kit `stage_templates.new_stage` 创建 Documents 目录失败日志，未阻止600步完成，与速度不一致无关。不能将其表述为“整个日志零 Error”。

## 5. Joint3 比较

统一使用 after-update q，先转 float64 再差分。`(q[n]-q[n-1])/dt` 是区间 `[t[n-1],t[n]]` 的平均速度，标在右端点；严格命名是 backward difference，与需求给出的差分公式一致。central difference 用 `(q[n+1]-q[n-1])/(2dt)` 标在 t[n]，不在没有未来样本的最终帧伪造中心差分。

startup 为 (0,0.5] 的60个速度区间；steady 为 (4,5] 的120个区间。q 的范围/均值包括区间两端。central steady 使用可计算的4到4.991667 s中心点；窗口定义均在原始时间数组中可核查。

| Joint3 指标 | startup 0–0.5 s | steady 4–5 s |
| --- | ---: | ---: |
| reported qd mean / rad/s | −0.023365287 | −0.130004448 |
| reported qd RMS / rad/s | 0.598953251 | 0.130004449 |
| reported qd max abs / rad/s | 2.563410997 | 0.130051628 |
| position difference mean / rad/s | 0.002240047 | −3.352761e−8 |
| position difference RMS / rad/s | 0.518041902 | 1.477972e−5 |
| position difference max abs / rad/s | 2.051882297 | 5.006790e−5 |
| reported − difference mean / rad/s | −0.025605334 | −0.130004414 |
| reported − difference RMS / rad/s | 0.332387036 | 0.130004416 |
| reported − difference max abs / rad/s | 2.398678660 | 0.130046666 |
| central difference RMS / rad/s | 0.489131099 | 9.322646e−6 |
| actual Δq / rad | 0.001120023 | −3.352761e−8 |
| Σ reported qd × dt / rad | −0.011682644 | −0.130004448 |

steady mean q=−0.0442006119 rad，q range=5.550683e−7 rad。假如 reported qd 真是持续的物理转速，1秒应变化 −0.130004 rad，约 **−7.45°**；实际只变化 −3.35e−8 rad。改用 trapezoidal integration 仍给 −0.130004297 rad，central difference 也仍接近0，不能用前后帧一格错位解释。

startup 波形有共同的落地/衰减动态，但数值不是全程相等；central difference 减少时间平均误差后，startup residual RMS 仍0.234656 rad/s。不能将“瞬态大体同形”误写成“瞬态精确一致，仅稳态有bug”。

### 六关节 steady sanity check

| Joint | reported mean / rad/s | difference mean / rad/s | residual RMS / rad/s |
| --- | ---: | ---: | ---: |
| 1 | 0.000337910 | −3.725290e−8 | 0.000338014 |
| 2 | 0.121918055 | −9.536743e−7 | 0.121919014 |
| 3 | −0.130004448 | −3.352761e−8 | 0.130004416 |
| 4 | −0.001549190 | −4.656613e−9 | 0.001549285 |
| 5 | 0.009010038 | 0 | 0.009010084 |
| 6 | −0.001951050 | 0 | 0.001951074 |

六轴都有不同幅度的同类偏差，joint2/3尤其明显；不是joint3 index取错。

## 6. 根因：TGS frame endpoint 与 frame-average 不同

NVIDIA PhysX 官方文档专门将此问题称为 **TGS Steady-State Velocity and Position Discrepancy**：外力在整个 dt 开头一次施加，而 drive 在 TGS position substeps 中逐次求解，可以形成位置每帧回到近似同一点、最后速度却非零的数值稳态。参见 [PhysX Simulation：该问题的官方解释](https://nvidia-omniverse.github.io/PhysX/physx/5.8.0/docs/Simulation.html#tgs-steady-state-velocity-and-position-discrepancy)。此处使用较新版文档解释机制，不声称本地运行的是PhysX 5.8。

更早的 [PhysX 5.4.1 SceneFlag 定义](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/_api_build/structPxSceneFlag.html) 已说明 `eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS` 关闭时重力/外力每帧施加一次，开启时按position子步施加；本地106.5.7 PhysX扩展的 `omni.usd.schema.physx/plugins/PhysxSchema/resources/schema.usda` 也有该属性，运行时读回确实为False。

[PhysX 5.4.1 TGS说明](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/RigidBodyDynamics.html#projected-gauss-seidel-and-temporal-gauss-seidel) 和 [2023年官方 Implicit Spring Joint Drives 技术说明](https://nvidia-omniverse.github.io/PhysX/physx/5.3.0/_downloads/6acf3afb8f69452757e0e766b5a22978/implicitDrives.pdf) 区分了position子步积分、velocity iterations以及最终回传状态。概念上，frame Δq 取决于整个子步速度序列的积分，不能一般地用最后返回的速度乘整个dt重建。

因此“reported qd 与位置差分不同”在这里是数值积分/求解状态的性质，不是缓存给了另一个帧。官方机制、本地flag和32次position iterations、awake状态、两条读取通路一致及原轨迹精确复现共同支持 **F（numerical，不是持续真实运动）**。A/B/C/D/E均不符合本次证据；不需要以mixed分类掩盖已排除的采样问题。

边界：没有为了确认因果而打开flag、减少iterations、改变dt/重力或drive。官方单轴推导解释现象，不精确预测此多关节浮动机器人每个轴的偏差数值；具体幅值还依赖当前构型、drive、接触和solver。不能把本报告当作“开启该flag后当前资产一定全部正确”的验收。

## 7. 正确读取契约

```python
robot.set_joint_position_target(q_target, joint_ids=arm_ids)
robot.write_data_to_sim()
sim.step()
robot.update(dt)              # 每个实际 physics step 一次，dt 对应真实推进量
q = robot.data.joint_pos.clone()
qd = robot.data.joint_vel.clone()
# 同一 post-step state；root/body observation 也在此读取。
```

跨step保存必须复制；不要在 sim.step 和 robot.update 之间读 observation，不要对同一步重复 update(dt)，不要通过 direct getter alias 偶然刷新缓存。若未来使用 scene/env 已负责 update 的生命周期，不再另加第二次 update。

这个顺序解决 state freshness，**不会**将 TGS solver velocity 变成 frame-average physical velocity。当前正式loop已经满足，不建议修改正式loop。

## 8. 对 future observation 的影响及下一步边界

对“可以直接冻结为未来 task/RL、尤其 Sim/Real 通用的实际 joint velocity observation 吗？”回答：**NOT YET JUSTIFIED**。

`robot.data.joint_vel` 可以如实读取和记录 raw PhysX DOF solver state；其API来源和生命周期没有错误。但当前静止构型会出现约0.13 rad/s的偏差，不能仅凭正确update顺序就将它当作实机关节编码器速度的等价物，也不宜直接用于“静止”等物理语义判定。未来需单独决定velocity observation契约，并验证所选物理配置或估计方式；本轮不加filter、不替换velocity、不实现RL。

正式代码修改需求：**NO（本轮未证明任何正式读取loop错误）**。若以后要改变外力施加策略等physics行为，应作为新的受控实验并重新验证，不能作为此次状态读取修补顺手实施。beta1 acceptance redesign仍留待下一轮。

## 9. 修改与复现范围

本轮只新增独立诊断、该报告、新generated目录，并在 DEVELOPMENT_HISTORY 追加短记录。controller/config/home/actuator/physics/USD/URDF/threshold/acceptance 和上轮 `generated/arm_hold_diagnostic/` 均未改变；前后文件hash对比见新输出目录的 `file_verification.json`。

运行命令（本轮已执行；不属于正式验收）：

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python -B tools/diagnostics/diagnose_joint_velocity_semantics.py > generated/joint_velocity_diagnostic/run.log 2>&1
python -B tools/diagnostics/diagnose_joint_velocity_semantics.py --analyze
```

离线分析对照上轮已有 `generated/arm_hold_diagnostic/nonzero_planar.npz`，不写回旧数据。完整current-source路径和hash保存在 `source_audit.json`。无commit/tag。

> v1.0 历史证据政策：本文旧 generated 路径对应的 raw output 已在仓库外 pre-v1.0 archive 保留，可按 manifest 原路径查找；归档 SHA-256 与保留结论见 [V1_0_RELEASE.md](V1_0_RELEASE.md)。
