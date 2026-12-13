# RL-2：主动观察与 RGB-D 感知实验记录

实验日期：2026-12-08；中断后文档收尾：2026-12-11。
分支 `research/active-view-ppo`，起点及当前 HEAD `c1fc85deeb97db7b2becc74ebf286faa4f59b1dd`。未提交。

**整体状态 PARTIAL；唯一一次主动观察实验 FAIL（执行前拒绝）。没有实际到达 V0/V1/V2，没有取得本轮目标 RGB-D 感知结果，不能宣称主动观察闭环完成。** 已完成感知、任务编排、几何筛查和导出代码；纯计算检查通过，实际运动及感知链仍待验证。

## 1. 场景、Home 与候选观察姿态

保持历史 `experiment1_table50` 不变：桌面上表面 0.50 m、厚 0.02 m、X 深度 0.60 m、Y 宽度 1.60 m，前沿 X=0.90 m。红色目标是 0.05 m 立方体，初始中心 `(1.00, 0, 0.527) m`（含 2 mm 落桌净空）；蓝色动态遮挡物尺寸 `(0.045, 0.08, 0.12) m`，初始中心 `(0.95, 0.04, 0.562) m`。沉降后状态由 PhysX 决定，未固定或移动遮挡物来制造可见性。

机器人仍采用 parallel，底盘原始出生位置不变，沉降后提交零速度。没有改机器人/夹爪几何、物理参数、安装外参、历史 preset 或 Common Action，也没有使用 episode 初始化瞬移。本轮选择实际执行 Home→观察姿态的路线，但该路线未通过筛查。

- **Home**：原收纳构型，第 5 轴目标约 97.2°，相机主要向下看底盘；不是任务观察位置。
- **中间姿态**：参考历史相机演示的第 5 轴 34° 构型；历史成功不能代替 parallel、新任务门槛下的路径检查。
- **V0**：第 5 轴 18°，第 1 轴 −4°。
- **V1/V2**：保持第 5 轴 18°，第 1 轴分别 −16°、+8°，获取小范围侧向视差。

其他关节保持原配置：`q2=-1.6406094969, q3=-0.0453785606, q4=-0.0087266463, q6=-0.0401425728` rad。完整六轴配置在 `mobile_manipulator/tasks/active_view/config.py`。使用已有 URDF FK，沿实际相机固定安装链到 optical frame；没有把 TCP 位姿当相机位姿，也没有引入新 IK 求解器或视点搜索。

| 视点 | q1 / q5（rad） | 预测相机位置（world，m） | 预测 optical +Z 方向 | 实际到达 |
| --- | --- | --- | --- | --- |
| V0 | −0.069813 / 0.314159 | (0.2455, 0.0225, 0.6537) | (0.9777, −0.0711, −0.1976) | NOT RUN |
| V1 | −0.279253 / 0.314159 | (0.2460, −0.0180, 0.6537) | (0.9416, −0.2728, −0.1976) | NOT RUN |
| V2 | 0.139626 / 0.314159 | (0.2366, 0.0620, 0.6537) | (0.9711, 0.1338, −0.1976) | NOT RUN |

上表是使用本次沉降后的根位姿计算的 **FK 预测**，不是三个实际相机测量。离线视野计算以固定已知目标区域为场景设计先验；不会将目标真实位置传给运行时感知函数。

## 2. 路径、执行约束与失败定位

计划路线：`Home → 34°中间姿态 → V0 → V1 → V0 → V2`。不是全连接视点图。所有控制仍委托 `SimulationRuntime`，不复制物理步进链。

执行前按最大单关节间隔 0.01 rad 采样，核查运行时关节限位/速度限值，并复用 `scene/collision_geometry.py` 的真实 collider 局部包围盒、URDF FK 与 SAT 分离轴计算。parallel 手指采用沉降后实际位置相对 link6 的变换，保持原开度，不套用旧 G1 六旋转关节 FK。额外考虑 link6 的相机/工具视觉包络。

外部检查包括桌板、桌腿、目标和遮挡物，保守净空门槛 30 mm。自身检查只覆盖工具/手指对底盘及 link1–3、link3–5 对底盘等选定非相邻组合，门槛 5 mm；**不是全机器人自碰撞或连续碰撞证明**。正 SAT 间隔是包围体分离的下界，包围体重叠不等于网格碰撞。固定场景几何仅用于此原型路径设计，不代表未知环境在线避障。

执行代码使用 `submit_arm_target`、`command_result` 和 safety ticket。速度 0.35 rad/s；每段最多 12 s 仿真时间。须目标生成完成、实际误差 ≤0.01 rad、实际速度 ≤0.02 rad/s，连续约 0.2 s 内关节变化范围 ≤0.002 rad，随后等待时间戳晚于稳定时刻的新 RGB-D 帧。基础接触安全仍生效；任务额外禁止 Robot–Scene 接触，监测底盘 XY 漂移及物体位移/转角，不修改 Foundation 的 Robot–Object 角色语义。

### 唯一一次运行的结果

初始化、场景加载、原姿态沉降和 FK/实际刚体位姿一致性检查完成。随后在第一段执行前拒绝，**尚未提交任何 Arm 观察运动命令**。

| 实际检查 | 结果 |
| --- | --- |
| FK/实际刚体位置最大差 | 约 `1.079e-7 m`（parallel 手指相对变换来自本次实际反馈，不能视为独立模型标定） |
| FK/实际姿态最大差 | 约 `8.305e-7 rad` |
| Home→34° 路径采样 | 112 点 |
| 该段最小外部 OBB 净空下界 | `0.527575 m`；右指与桌板 |
| 该段最小选定自身 OBB 净空 | `0.00103443 m`，小于 0.005 m 门槛，因此拒绝 |
| 已提交观察运动 / 已采集视点 | 0 / 0 |

失败后仅使用 USD 读取库及 FK 离线复算，**没有启动第二次 Kit/Isaac**。定位到最小间隔发生在 **第 0 点（原 Home）**：`xarm_right_finger/parallel_shape` 对 `base_footprint/collisions` 的合并几何包围盒，得到 `0.0010344256 m`，与运行记录吻合。因此目前是新任务的保守筛查与原收纳构型不兼容，不能据此宣称机器人真实自碰撞、夹爪失稳或 Foundation 损坏。

针对已配置 V0→V1、V1→V0、V0→V2 做有界离线自身包络筛查，每段 22 点，最小约 85.23 mm。该结果没有在实际运行中验证，也未在这份离线补充中重查外部几何；**不据此标记这些转移已安全执行**。

未放宽任何门槛。运行后只改进了拒绝报告（保存最小间隔对应部件、采样点和 q）、将原 5 mm 数值集中到任务配置，以及修正结果范围文字；没有再次运行 Isaac 验证这些记录改动。

## 3. 感知、累计及真值隔离

纯模块 `mobile_manipulator/perception/rgbd.py` 不导入 Isaac，不读 USD 或物体真实位置。

1. RGB uint8 转 HSV（H 归一化到 [0,1]），红色 H≤0.045 或 H≥0.96，蓝色 H∈[0.53,0.72]；S≥0.45、V≥0.12，连通区域至少 12 像素。阈值是尚待本场景图像验证的初值。
2. 深度使用 optical Z 米制值，保留有限、正值且小于 3 m 的像素。按本帧实际 K 反投影：`[(u-cx)Z/fx, (v-cy)Z/fy, Z]`，不把 Z 当射线距离，不用真机 YAML K 替代渲染 K。
3. 列向量语义 `p_reference = T_reference_optical @ p_optical`。函数可接受其他参考系；本任务传入帧的 `T_world_optical`。固定任务 ROI 为 world `[(.88,-.30,.48),(1.30,.30,.75)] m`，属于显式工作区先验，不是隐藏目标中心。
4. 分别输出红/蓝 mask、可见像素数、有效深度数/比例、有效性、参考系点云。至少 12 个有效深度点才标有效；无检测不以真值补齐。
5. 目标点云统一到 world 后按 5 mm 体素累计，保存实际观测点的体素均值、原始点数、新增/累计体素数和访问序列。这只是去重，不是占据地图或 TSDF。新 Reset generation 自动清空，旧 generation 拒绝。
6. 估计仅为可见表面质心、AABB、范围和标准差。**未实现物体几何中心补全或视觉抓取中心估计**；部分可见表面的质心通常有偏差。

`tasks/active_view/evaluation.py` 单独读取目标实际中心，计算质心到真中心的距离；也为观察期间的物体扰动监测提供真值。评价数据不会传回分割、点云生成或位置估计。没有 Actor、reward 或抓取后端。

## 4. 实际观察及定量结果

| 指标 | V0 | V1 | V2 | 累计 |
| --- | --- | --- | --- | --- |
| 实际到位与新帧 | NOT RUN | NOT RUN | NOT RUN | NOT RUN |
| 红/蓝分割、有效深度比例 | 无数据 | 无数据 | 无数据 | 不适用 |
| 目标点数/体素数 | 无数据 | 无数据 | 无数据 | 无数据 |
| 可见质心及真值误差 | 无数据 | 无数据 | 无数据 | 无数据 |

“无数据”不能记成零误差、零像素的实际测量。最低两个实际视点的条件未满足。当前只证明代码的基本几何计算与安全拒绝行为，未证明视点互补性、感知精度或主动观察效果。

## 5. 代码职责与调用关系

```text
launch/experiments/active_view_rgbd.py（外部 AppLauncher、单 worker、总超时）
  → tasks/active_view/experiment.py（确定性顺序、稳定/新帧等待、结果编排）
      → path_check.py + 既有 collision_geometry/FK（执行前只读筛查）
      → 既有 SimulationRuntime（唯一物理循环、命令、状态、RGB-D、安全、关闭）
      → perception/rgbd.py（传感器数据 → mask/点云/累计/统计）
      → evaluation.py（独立真值评价）
      → visualization.py（PNG/PLY/NPY/JSON 导出）
```

`config.py` 集中视点、运动/稳定约束、ROI 和感知配置。原 `active_view_preview.py`、GUI、Mission、运行核心、控制器、物理配置均未修改。新代码不依赖 CarNav，不安装依赖。

本轮文件：新增上述实验入口、`perception/{__init__,rgbd}.py`、`tasks/active_view/{__init__,config,path_check,experiment,evaluation,visualization}.py`、`tests/test_active_view_rgbd.py` 和本文；修改 `COMMAND.md` 加入入口与未完成状态。共 11 个新增文件、1 个修改文件。

## 6. 运行方式、证据与查看方式

已执行命令（不要覆盖这个历史输出目录）：

```bash
conda activate env_isaaclab
cd ~/isaac/projects/mobile_manipulator
python launch/experiments/active_view_rgbd.py --device cuda:1 --render-gpu 1 \
  --kit_args="--/renderer/multiGpu/enabled=false" \
  --out generated/experiments/rl2_active_view/run_20261208_01
```

后续获准运行时省略 `--out`，自动建立新时间戳目录。**当前代码仍保留会拒绝 Home 路径的条件，不建议未解决阻塞就重复运行。** 正式入口说明见 [COMMAND](../../COMMAND.md)。

证据目录：[run_20261208_01](../../generated/experiments/rl2_active_view/run_20261208_01/)。

- `run.log` / `report.json`：唯一一次实际初始化、拒绝原因、设备、预期视点、关闭记录。实验 FAIL；Kit worker 退出码 0，外层入口按失败状态退出码 **1**，不能以 Kit 退出码 0 冒充实验通过。未超时。
- `offline_clearance_diagnosis.json`：离线定位 Home 的右指/底盘包围盒；对应 `.py` 保存读取/FK 复算代码。
- `offline_candidate_screening.json`：已配置候选转移的离线自身包络筛查；对应 `.py` 为诊断副本。
- [planned_views_NOT_EXECUTED.png](../../generated/experiments/rl2_active_view/run_20261208_01/planned_views_NOT_EXECUTED.png)：可直接用图片查看器打开的已知场景/FK 设计图，标题明确标注未执行。**不是仿真截图、传感器图像或实际观测证据。**

本次没有保存 V0/V1/V2 的 RGB、深度、分割、PLY 或实际场景截图，因为在采集前已经停止。导出代码已准备：每个到达视点输出 `*_rgb.png`、`*_depth_preview.png`（0–2 m 色阶）、`*_depth_m.npy`（原始米制）、mask/叠加图、JSON 中的 K/T/q/帧代次、红蓝及累计 PLY、`*_cloud.png` 与汇总 `summary.png`。这些导出分支尚未在本轮实际传感器数据上验证；不把计划文件当作已经存在的结果。

## 7. 实际测试范围及环境

2026-12-08 启动前宿主检查：双 RTX 3070 Ti 8 GiB，GPU 0/1 空闲约 7826/7126 MiB，系统可用内存约 54 GiB，无其他 Isaac 实例，未设置 CUDA_VISIBLE_DEVICES。实际 Physics=`cuda:1`、RTX activeGpu=1、multiGpu=false。env_isaaclab 未调整依赖。

- **4 项定向离线检查通过**：先运行 3 项（RGB/连通域/缺测、反投影与坐标变换、累计与 Reset），失败分析后单独运行新增 1 项（两端可通但中间碰撞的路径必须拒绝）。没有运行全量测试。
- 对应命令为 `python -m unittest tests.test_active_view_rgbd -v`（当时 3 项），随后 `python -m unittest tests.test_active_view_rgbd.RGBDTests.test_path_checks_intermediate_states_and_reports_rejection -v`。它们是合成数据检查，不能替代真实图像/运动验证。
- **Isaac 启动总数 1**，约 35 秒后结束，预算上限 600 秒；结束后已在宿主进程空间确认无残留实例。12 月 11 日继续收尾未新增启动。
- 语法及 `git diff --check` 收尾检查另行完成。运行后报告字段改动仅有静态/定向离线依据，没有第二次运行记录。
- 不运行历史 Mission、抓取、全量 Safety、CPU/CUDA 双端、CartPole 或 PPO。Foundation/RL-1b 历史报告只作为未修改基础模块的既有依据，不替代 RL-2 新功能验收。

## 8. 后续处理与 RL-3 前置条件

先完成 RL-2，再进入视觉抓取：

1. 精确核查 Home 右指与底盘的实际几何关系，避免把合并包围盒的保守间隔当作真实接触。不能直接删除初始采样点或降低门槛取得 PASS。
2. 优先考虑按用户允许的独立任务 episode 初始化设置 V0，保留原 Home 定义。需要先核查完整初态及后续路径的限位、外部几何、自身干涉、夹爪/相机关系，并明确初态设置不是实际运动成功。本轮未修改运行核心加入该能力，也未实现该替代路线。
3. 经确认获得新的运行预算后，在一次实例内完成至少两个实际视点、稳定后的 RGB-D 和感知输出。当前约 8 cm 总侧向基线是否提供足够互补信息尚未确认。
4. 根据真实图像检查 HSV 阈值、工作区 ROI、外参/采样一致性和边缘深度；评估可见质心的偏差，再决定可解释的已知尺寸中心估计及可靠性判据。
5. RL-3 才将视觉估计接入独立抓取后端；不使用真值填补感知，不把观察对抓取毫无影响的 oracle 演示当作主动感知结果。

与 V0 的差异仅是本阶段采用三个固定视点、单一历史布局、不随机化、不抓取；这些属于研究原型收敛，未覆盖或改写两份原始设计文档。当前阻塞是任务初始路径的保守检查，不是 PPO 算法、GPU 启动或必须引入 cuRobo 的证据。本轮到此停止，不 commit/tag/push。
