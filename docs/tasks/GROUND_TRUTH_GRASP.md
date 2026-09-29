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
