# Ground-Truth 真值抓取（C2）

`launch/missions/01_ground_truth_grasp.py` 是一个独立 tutorial-style 示例，在 `tabletop40` 中完成一次确定性的自上而下抓取。它读取 Isaac 中已稳定的 dynamic cube runtime pose，使用 Isaac Lab 2.1.1 的 `DifferentialIKController` DLS 生成关节目标，并通过现有绝对关节位置轨迹和归一化夹爪 action 执行。它不使用相机数据、物体附着、传送，也不依赖除共享抓取逻辑以外的 task framework。

当前 target cuboid 每边长 5 cm，质量 0.10 kg；尺寸和质量是临时场景配置。抓取时，mission 读取实时 finger mesh bounds，将计划中的工具位姿上移，使指尖侧面对方块有名义 3 cm 的竖向重叠，预测桌面净空为 2 cm。闭合后的实测指尖最低点约 z=0.415 m，比 z=0.400 m 桌面高约 1.5 cm；方块顶面约 z=0.450 m，因此实际 finger/cube 竖向重叠约 3.5 cm。该几何计算针对观察到的指尖位置过低问题，不改变机器人几何或碰撞形状；这些数值只用于 C2 抓取摆位，不是通用碰撞求解器。

机器人配置的 home 工具坐标系已是 top-down：工具 `+Z` 朝下，工具 `+Y` 是水平夹爪开合轴。Mission 保持此方向，沿工具 `+Z` 接近。它先在当前底盘位姿求解；只有 IK 不可达时，才通过 guard 限制的 `+X` base action 向前 staging。`pregrasp`、`grasp`、`lift` 解均检查收敛、有限值、runtime joint limits 和 FK 位置/姿态误差。解支保持接近当前机械臂状态。项目没有通用 self-collision checker，因此当前结论只适用于这组确定性验证姿态。

执行顺序：等待方块稳定、读取 runtime pose、打开夹爪（`g=1`）、移动到 pre-grasp、以临时 25°/s 速度接近、经 driver joint 和 PhysX mimic 关闭夹爪（`g=0`）、确认左右指同时接触、抬升并保持 0.5 simulation seconds。成功条件包括双侧 finger contact 仍有效、方块底面高于桌面至少 5 cm、方块相对夹爪漂移小且高度稳定。报告保存 runtime target pose、规划位姿和关节解、指尖 mesh bounds、3 cm 接触摆位、contact events、方块初始/最高/最终高度及 hold 指标。

运行可视化示例：

```bash
conda activate env_isaaclab
python launch/missions/01_ground_truth_grasp.py
```

单次任务完成后会保持 GUI，供用户观察。自动 diagnostic 执行三轮、分别 reset 后抓取，并在结束时退出：

```bash
python tools/diagnostics/check_ground_truth_grasp.py
```

证据保存至 `generated/evidence/ground_truth_grasp/<run_id>/`。这是基于仿真真值的工程验证，不代表视觉抓取或真机抓取能力。相机处理、抓取候选搜索、通用自碰撞检查、接触力验证和真机实验均不属于 C2。

## C2 验证结果

单次可视化 mission 通过，随后自动 reset/repeat 三轮均 PASS。每轮都记录到左右 finger collision path 与方块的接触。方块初始中心 z=0.4250 m，最高中心 z=0.5343–0.5344 m，稳定中心 z=0.5343–0.5344 m，稳定底面 z=0.5093–0.5094 m；验收要求底面达到 0.45 m。0.5 s hold 内相对夹爪漂移约 1.66 mm。测量摆位以 3 cm engagement 为目标，IK 目标相对名义抓取位置上移约 2.84 cm。未使用假附着，也未修改碰撞、材质或模型。逐轮位姿、IK、接触和方块高度记录位于 `generated/evidence/ground_truth_grasp/20260930_012306_757699/`。

## Mission 02：带 wrist RGB-D 的同一真值抓取

```bash
python launch/missions/02_ground_truth_grasp_rgbd.py --camera-preview
```

Mission 02 默认 `real_intrinsics` 与推荐 `[-4,-94,-2.6,-0.5,34,-2.3]°` 观察姿态。顺序为 reset/target settle → observation → fresh-frame before capture → 保持 observation 向桌前 staging → 保存桌前 observation 图像 → 直接从 observation 进入原 C2 settle、IK、open/pregrasp/approach/close/lift/hold/verify → fresh-frame after capture → 保持 GUI。到桌前不回 home，不 reset 底盘。

起始关节姿态和目标抓取朝向分开：02 在首次 settle 后读取原 home 的已验证 top-down 工具朝向，通过共享任务的可选 `grasp_orientation_world_wxyz` 传入。IK 仍从桌前实际 observation 关节状态求解，直接执行到 pregrasp 的轨迹。01 未传该参数，继续使用原来的当前工具朝向。两个 mission 共用 `ground_truth_grasp.run(trials=1)`；抓取几何偏置、IK 参数、gripper action、接触与判据不变。Camera 数据当前只用于观察和取证，不参与抓取决策。

按本轮追加要求，02 复用从 C2 提取的 `stage_base_at_table`，巡航命令最终采用 0.4 m/s；保持抬高的相机观察桌面。距 guard 边界不足 `0.4×0.15+0.025=0.085 m` 时切回已验证的 0.08 m/s 到位速度。guard 的 0.12 m clearance 和 0.15 s prediction horizon 不变。01 仍先检查可达性，仅必要时调用同一 helper 的默认 0.08 m/s staging。

保留原 GUI 的焦点变化/stop 清除底盘命令规则，不自动恢复被清除的运动；Mission 02 只增加焦点事件日志。关闭窗口时在 render 后检查运行状态，避免继续读取已释放的 PhysX view。

02 使用共享任务的 `stable_contact_close=True`：左右 finger 的真实 PhysX 接触连续保持 0.5 s 后进入 lift，避免夹住 cube 后仍等待空夹完全闭合的关节目标直至 4 s 超时。若 4 s 内未形成稳定双侧接触则 FAIL，不执行 lift。02 的 lift 使用已有 development speed 45°/s；approach 仍为 25°/s，lift 后 0.5 s hold 和原验收门限不变。01 默认仍采用原 close 等待与 25°/s lift；无 gripper action 或 physics 参数变化。

输出位于 `generated/evidence/ground_truth_grasp_rgbd/<run_id>/`：`rgb_before_grasp.png`、`depth_before_grasp.npy`、`depth_before_grasp_vis.png` 与对应 after 文件、桌前 `*_observation_at_table.*`、`camera_info.json`、`grasp_result.json`。后者原样复用共享任务 report 格式；共享 C2 仍保存自己的原有结果。Camera preview 持续随 wrist 运动，逐 fresh frame 核对有效 RGB/Depth 和 mount following。最终局部遮挡不是 Camera 失败条件。未实现 C4、视觉检测、RL、noise 或 real driver。

### 当前 Mission 02 验证

带 `--camera-preview` 的最终运行 PASS，证据目录为 [20260930_170813_283275](../../generated/evidence/ground_truth_grasp_rgbd/20260930_170813_283275/)。巡航 0.4 m/s、桌边 0.08 m/s，staging 后 root x≈0.39785 m、机器人 front x≈0.76827 m；guard 依据当前完整机器人边界，到位 root 不要求等于 home 姿态的值。观察前/桌前 joint5 读回均≈34.264°，目标完整在画面内；直接从 observation 进入 pregrasp，没有 home/reset。双侧 finger 在 lift 前后均有真实接触，稳定 cube 底面 z≈0.50779 m，高于 0.45 m 门限，0.5 s hold 相对漂移≈1.696 mm，verify PASS。

同一 observation 起始流程的优化前后对照：close/hold 从 540 步（4.50 s）降为 82 步（0.683 s），其中稳定双侧接触为 60 步（0.5 s）；lift 从 488 步（4.067 s，25°/s）降为 272 步（2.267 s，45°/s）。上述为仿真时间，Camera 渲染的墙钟耗时另受运行吞吐影响。436 次新帧 RGB/Depth 与 mount following 检查通过；before、桌前、after 均有 307200 个有效 depth 像素。正常关闭窗口后记录 `DEMO_CLEANUP_COMPLETE`，无 traceback，宿主进程完全退出。

最终 Mission 01 regression [report.json](../../generated/evidence/ground_truth_grasp/20260930_171602_745375/report.json) PASS：默认 staging 0.08 m/s 到 root x≈0.44785 m；close 仍为 540 步、lift 仍为 25°/s，双侧接触、lift/hold/verify 通过；正常关闭无 traceback。Camera `sim_default` regression 为 [camera_metadata.json](../../generated/c1_camera/20260930_164012_862298/camera_metadata.json)，36 次 fresh-frame 与原 arm/base/reset 检查 PASS。

> v1.0 历史证据政策：本文旧 generated 路径对应的 raw output 已在仓库外 pre-v1.0 archive 保留，可按 manifest 原路径查找；归档 SHA-256 与保留结论见 [V1_0_RELEASE.md](../version_log/V1_0_RELEASE.md)。
