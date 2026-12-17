# 底层麦轮底盘仿真建模取舍分析：是否需要还原麦轮运动学与轮地摩擦？

> 日期：2026-12-16（M2D.5 独立复核后正式收口版）  
> 关联阶段：M2D 连续底盘物理闭环（`exp03d_mobile_joint_greedy`）  
> 结论：**正式收口——保留当前“无摩擦固定圆柱法向支承 + 理想平面全向速度控制 + 作业期位姿保持反馈”方案，现阶段不恢复麦轮多滚子动力学与轮地摩擦，亦不新增底盘定位/停车扰动子课题。**

---

## 1. 现状核查：仿真分层实现 vs 实车上位机接口

1. **仿真分层实现**（[kinematics_v02.urdf](file:///home/xiangchen/isaac/projects/mobile_manipulator/description/runtime/kinematics_v02.urdf)、[planar_support.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/scene/planar_support.py)、[planar_base.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/control/planar_base.py)、[mobile_base_nav.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/control/mobile_base_nav.py)）：

| 仿真层次 | 仓库当前实现 | 论文可支持的科学结论边界 |
| :--- | :--- | :--- |
| **轮地支承** | 四个简化圆柱车轮以 `fixed` 关节固连于底盘；`planar_support.py` 对轮地接触绑定零静/动摩擦材料（`combine="min"`），仅保留竖向法向支承 | 维持重力与竖向接触，**不影响**夹爪、目标物体与货架的真实 PhysX 接触摩擦 |
| **平面移动** | `planar_base.py` 每步将本体平面指令 `[vx, vy, wz]` 转世界系并写入底盘根部平面速度与偏航角速度，保留 PhysX 竖向速度与俯仰/横滚角速度 | 可客观评估连续换位、沿途几何通行性及任务级运动代价；**不评估**电机力矩、轮地牵引、打滑或实际能耗 |
| **作业驻车** | `mobile_base_nav.py` 在机械臂作业期基于理想世界位姿计算小幅保持速度（平移死区 `0.5 mm`、偏航死区 `0.002 rad`，平移限幅 `0.15 m/s`） | 等价研究假设为“停稳后具备作业期位姿保持能力”；不据此推断实车驻车精度 |
| **机械臂与抓取** | `grasp_executor_6dof.py` 全程通过 PhysX 推进机械臂关节动力学、夹爪闭合接触、货架微抬抽出与 2 s 悬停 | 可报告给定底盘抽象假设下的真实 PhysX 抓取与抽出结果，避免表述为全车麦轮动力学验证 |

2. **实车上位机接口事实**（只读核查 [serial_node.py](file:///home/xiangchen/isaac/projects/CarNav/src/robot/drivers/serial_to_stm_py/serial_to_stm_py/serial_node.py) 与 [chassis.yaml](file:///home/xiangchen/isaac/projects/CarNav/src/robot/drivers/serial_to_stm_py/config/chassis.yaml)）：
   - 实车 ROS 2 上位机以串口向 STM32 发送本体三轴速度指令 `[vx, vy, wz]`，`chassis.yaml` 中两个软件速度死区默认均为 `0`；
   - 因实车负载较重、轮式打滑误差大，项目已关闭轮式里程计，定位采用 `MID360 + 独立 WIT IMU + Cartographer`；
   - 仓库内不含 STM32 下位机固件源码，因此**不对下位机内部电机闭环或停车锁止策略作未经核实的声明**。

3. **驻车保持反馈的实测证据（区分端点位移与全过程峰值漂移）**：
   - 在初版 M2D-1（[165927](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp03d_mobile_joint_greedy/20261216_165927_m2d1_verify_exp03c_shelf35/summary.json)，未启用驻车保持）中，5 个用例从最终规划时刻到回合结束的底盘端点平移差为 **`7.14–32.31 mm`**（两个失败例 `S3a`、`S5` 分别为 `15.12 mm` 与 `32.31 mm`）；
   - 启用驻车保持后的 M2D-1（[170843](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp03d_mobile_joint_greedy/20261216_170843_m2d1_verify_exp03c_shelf35/summary.json) 与 [172010](file:///home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp03d_mobile_joint_greedy/20261216_172010_m2d1_verify_exp03c_shelf30/summary.json)）中，端点平移差降至 **`0.41–0.54 mm`**（逐幕复核表见 [20261216_review_base.csv](file:///home/xiangchen/isaac/projects/mobile_manipulator/docs/research/experiments/exp03d_mobile_joint_greedy/20261216_review_base.csv)）；
   - **严谨性说明与 M2D.5 逐物理步峰值实测**：上述 `0.41–0.54 mm` 仅反映起止端点平移差，且修正前后部分用例的观察顺序与停靠站位亦同步改进，不能将成功率由 `3/5` 升至 `5/5` 全部归因于驻车保持。M2D.5 已在 `execute_grasp_6dof` 中按 120 Hz 逐物理步记录相对保持目标的全过程峰值与终值漂移；覆盖全部 **`87` 次真实 PhysX 抓取执行（88 幕基线 + 39 幕动作顺序/固定终点/探针，0 碰撞）** 的实测统计为：
     - **全过程平移峰值漂移**：中位数 **`1.34 mm`**，P95 **`1.53 mm`**，最大 **`1.54 mm`**（范围 `0.78–1.54 mm`）；
     - **末步端点平移漂移**：中位数 **`0.50 mm`**，最大 **`0.55 mm`**（与 `0.5 mm` 死区一致）；
     - **全过程偏航峰值漂移**：中位数 **`0.11°`**，最大 **`0.15°`**（末步最大 `0.11°`）。
     以上数据客观区分了端点差（`~0.5 mm`）与作业期真实峰值（`≤ 1.54 mm`），印证该机制足以将机械臂作业期反作用漂移稳定控制在毫米级，满足后续上层决策研究需要。

---

## 2. 为何现阶段不恢复麦轮滚子或单独开启轮地摩擦

1. **不应单独调高轮地摩擦**：当前 URDF 中四个圆柱轮与底盘为 `fixed` 固定关节，若仅将摩擦系数改为非零，相当于令四个不可转动的圆柱体在地面上滑动拖行，反而引入与真实麦轮滚动不符的切向阻力与非真实动力学扰动。
2. **完整麦轮建模超出当前课题研究边界**：若要忠实复现麦轮驱动，需独立建立四轮旋转副、45° 滚子运动学/接触模型、轮速逆解与力矩/打滑标定（参见 NVIDIA Omniverse 全向轮控制器架构将车体指令到各轮关节的运动学映射独立拆分）。本仓库尚未对多滚子方案做专门的仿真耗时与传感器噪声对照实验，但该工作本身属于底盘动力学建模子课题，偏离本论文聚焦的**抓取可执行性评价与主动感知—移动构型协同决策**核心研究问题。
3. **分层演进留口**：后续若确需评估斜移与转向合成时的电机轮速饱和约束，可在车体速度接口层独立加入四轮逆运动学速度限幅，无需重构滚子多体碰撞。

---

## 3. 正式论文中的建模假设表述规范

后续论文实验设置章节统一采用如下客观表述：

> 本文假设移动机器人已抵达目标局部操作区域，且底盘局部位姿已知。仿真中底盘采用车体平面全向速度控制模型及作业期间的位姿保持机制，轮地接触提供法向支承；机械臂、夹爪及被操作物体通过 PhysX 物理引擎完成动力学、接触与取出仿真。本文主要评价主动感知、底盘站位选择与抓取动作对任务成功率及运动代价的影响，暂不研究麦克纳姆轮驱动动力学、轮地打滑特性及实车停车定位精度。
