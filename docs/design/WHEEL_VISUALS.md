# 麦轮纯视觉自转 B1

## 实现范围与目录

正式模块为 [mobile_manipulator/scene/wheel_visuals.py](../../mobile_manipulator/scene/wheel_visuals.py)，与 `gripper_visuals.py` 同属运行时视觉模块。2026-10-14 将误放在根目录的文件逐字节迁入正式包，SHA-256 为 `3e65d3a3fbb374cb54719d27b20153c38770d7403a2e004370d7847f8e8459cf`；未更改算法，没有兼容包装或第二份实现。原目录确认只有该文件，迁移后删除空目录。GUI 和定向测试原本已使用 `mobile_manipulator.scene.wheel_visuals`，迁移修复了实际导入失败。

GUI 在正式支撑配置完成后、`sim.reset()` 之前创建视觉对象，每步 `robot.update(DT)` 后读取实际速度并更新视觉。本轮补齐 `Demo.reset()` 的轮角归零调用；之前误放在初始化处的重复 reset 调用已移除。没有修改 PlanarBaseController、公共动作接口或物理资产。

## 保留的物理架构

Beta2 仍为标称全向平面模型：PlanarBaseController 写 root COM 的平面速度，PhysX 保留重力、法向支撑及非平面接触响应。URDF 四轮关节是 Fixed；正式导入资产已将这些固定连杆合并至 `base_footprint`，不是四个独立轮子刚体。平行夹爪配置下仍是 9 个刚体、8 个可动关节，没有新轮轴 DOF 或电机 Drive。

轮子 Visual 路径统一为 `/World/Robot/base_footprint/visuals/{name}/mesh`。其父 `{name}` 的局部原点是轮心，局部 +Y 是旋转轴。该 `visuals` 分支原来 instanceable，模块仅在当前 Stage 解除此视觉分支实例化，并写四个轮子 Xform 的矩阵；不保存资产，不旋转 Visual/Collision 的共同父节点。

| 轮序 | name | 相对轮矩形中心 XY（m） | 固定 Collision 路径尾部 |
|---|---|---|---|
| FL | front_left_link | (+0.186,+0.239) | collisions/mesh_3/cylinder |
| FR | front_right_link | (+0.186,-0.239) | collisions/mesh_4/cylinder |
| BL | back_left_link | (-0.186,+0.239) | collisions/mesh_1/cylinder |
| BR | back_right_link | (-0.186,-0.239) | collisions/mesh_2/cylinder |

支撑 Cylinder 的半径为 0.0753 m、宽度 0.042 m、轮心 Z≈0.075564 m；全轴距 0.372 m、轮距 0.478 m。Cylinder 自身的 Z 轴经原安装变换对应机体 -Y。Visual 原点和轴向经 USD 比较核实，不套用 Cylinder 局部轴或电机接线符号。现有轮网格半径约 76 mm，与支撑半径的小差异保留，未调整外观或支撑尺寸。

## 实际速度与视觉轮速

输入来自物理步完成后的 `robot.data.root_state_w` 与 `root_com_pos_w`。前者位姿属于 link frame，速度属于 COM frame，因此先计算轮矩形中心的实际速度：

`v_center_world = v_COM_world + omega_world × (p_center_world - p_COM_world)`

再投影到与控制器一致的水平 yaw 机体系，得到 `[vx,vy,wz]`。不使用未限幅键盘值；不把视觉结果反馈给控制器。

实际网格底部滚子轴向倾斜呈 FL/BR 同向、FR/BL 反向，见 [网格展开证据](../../generated/evidence/wheel_visuals/20261014_090917_456819/mesh_roller_directions.png)。按照名义 45° 滚子与当前坐标推导，绕各轮局部 +Y 的视觉角速度为：

```text
r = 0.0753 m，k = 0.186 + 0.239 = 0.425 m
omega_FL = (vx - vy - k*wz) / r
omega_FR = (vx + vy + k*wz) / r
omega_BL = (vx + vy - k*wz) / r
omega_BR = (vx - vy + k*wz) / r
```

实际代码从支撑半径及轮心位置读取几何值，并检查当前安装约定。轮角随物理 `DT` 积分并限制在 [-π,π)；仅视觉层将绝对值小于 0.001 rad/s 的轮速置零，消除静止 solver 微小噪声，等效轮缘速度约 0.0753 mm/s。Reset 精确恢复原始矩阵和零角度；Reset 后的真实沉降仍会产生很小视觉转动，不能强制冻结实际运动的表达。

## 验收与限制

离线 `tests.test_wheel_visuals` 三项测试 PASS，覆盖八种方向/叠加、yaw/COM 到轮中心转换、新旧两种资产初始化、视觉旋转、静止处理和 Reset。新旧资产的非视觉分支类型、API、属性、关系逐项一致；初始 Visual 世界变换一致。26 个受保护文件（含物理资产/参数、控制器、支撑配置、用户文档及夹爪视觉）hash 不变，见 [静态记录](../../generated/evidence/wheel_visuals/20261014_090917_456819/static_checks.json)。

运行使用双 RTX 3070 Ti 的活动显示设备 `cuda:1`，关闭多 GPU 渲染；Kit 明确记录 `IOMMU is disabled`。第一实例的 [原始报告](../../generated/evidence/wheel_visuals/20261014_090917_456819/report.json) 和 [逐步记录](../../generated/evidence/wheel_visuals/20261014_090917_456819/trace.json) 保留，以下阶段全部 PASS：

| 输入 COM 指令 | 实际视觉轮速均值 FL/FR/BL/BR（rad/s） | 结果 |
|---|---|---|
| 静止 | 0 / 0 / 0 / 0 | 稳态轮角不再变化 |
| 前进 0.1 m/s | +1.328 / +1.328 / +1.328 / +1.328 | PASS |
| 后退 -0.1 m/s | -1.328 / -1.328 / -1.328 / -1.328 | PASS |
| 左移 0.1 m/s | -1.328 / +1.328 / +1.328 / -1.328 | PASS |
| 右移 -0.1 m/s | +1.328 / -1.328 / -1.328 / +1.328 | PASS |
| 逆时针 0.2 rad/s | -1.079 / +1.083 / -1.174 / +1.178 | PASS |
| 顺时针 -0.2 rad/s | +1.079 / -1.083 / +1.174 / -1.178 | PASS |
| [0.1,0.06,0.2] | -0.545 / +3.207 / +0.950 / +1.712 | 四轮不同，PASS |
| 停止 | 0 / 0 / 0 / 0 | 稳态轮角不再变化 |

纯 yaw 时前后轮速度幅值略有差异，来自 COM 与轮矩形中心不重合的实际速度转换，非新增底盘误差模型。所有阶段逐帧确认角度积分与 Visual 实际矩阵一致；固定 Cylinder 相对 base 的矩阵、属性与关系不变，稳态四轮接地。实际 COM 平面速度误差最大约 0.0001654 m/s、0.0000596 rad/s，满足原 Beta2 分量阈值 0.005 m/s、0.008 rad/s，没有放宽。

第一实例总结果为 FAIL，原因是诊断额外要求 Reset 沉降后的累计角度 <0.001 rad，实际约 0.0011 rad；Reset 当刻精确归零及逐帧积分已经通过。该累计角度条件错误地把随后真实沉降当作归零残留。本轮保留原报告，不将其总 FAIL 改成 PASS；只修正诊断为“Reset 当刻精确归零，后续按实际速度积分，稳定后轮速为零且角度不变”，未修改视觉算法或任何 Beta2 判据。仅补测 Reset 和支撑审计，其他阶段不重跑。

Reset 定向补测 [091124 报告](../../generated/evidence/wheel_visuals/20261014_091124_473202/report.json) 为 PASS：当刻四轮角度精确为零，原视觉矩阵恢复；随后 120 步仍逐帧核对速度积分，最后连续 30 步轮速精确为零、角度不再变化（检查 atol=1e-12）。沉降后角度约 [-0.001083,-0.000936,-0.000933,-0.001107] rad，是新的实际运动，不是未清除的旧角度。[Reset 截图](../../generated/evidence/wheel_visuals/20261014_091124_473202/reset.png) 已查看。PhysX runtime audit 显示 9 个动态刚体、1 个 Articulation；四轮有效静/动摩擦均为 0，原有支撑配置不变。两次实例顺序执行，正常退出后宿主确认无残留进程。结合第一实例已通过阶段，B1 本轮定向验收完成；不代表首次总报告已通过。

截图：[初始](../../generated/evidence/wheel_visuals/20261014_090917_456819/initial.png)、[前进后](../../generated/evidence/wheel_visuals/20261014_090917_456819/forward.png)、[组合运动后](../../generated/evidence/wheel_visuals/20261014_090917_456819/combined.png)。截图为有限视角，转向及四轮隔离以逐帧矩阵和实际速度证据为准。

B1 不是实车轮速标定或真实滚子接触仿真。本轮未运行完整 Beta2、Mission、CPU/CUDA 双端回归、碰撞/抓取新测试。B2 涉及实车响应误差及 Domain Randomization，应待 PPO 动作空间、控制频率、实车响应实验明确后单独设计；本轮没有引入摩擦随机化、延迟、横移效率或新训练接口。

本轮文件变更仅为：移动视觉模块、补齐 GUI Reset 接入、新增 `tools/diagnostics/check_wheel_visuals.py`、本说明及夹爪报告的复用状态说明。已有 `tests/test_wheel_visuals.py` 未改判据，运行三项 PASS。最终语法/导入、旧路径引用、Markdown 链接与 `git diff --check` 通过。未暂存、commit 或修改任何 tag，用户文档和其他未提交成果保持原状。
