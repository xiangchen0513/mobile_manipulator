# AGENTS.md

本文件定义 mobile_manipulator 项目的长期开发规则。
除非用户在当前任务中明确要求修改，否则默认遵守。

---

## 1. 当前 Codex 会话的权限边界

当前会话负责 **mobile_manipulator 仿真工程**。

工作区：

```text
~/isaac/projects/
├── mobile_manipulator/
└── CarNav/
```

Codex 可以读取：

```text
~/isaac/projects/
```

下的所有文件，以便理解仿真工程、实车工程以及二者之间的 sim-to-real 接口。

但默认情况下，**只允许修改：**

```text
~/isaac/projects/mobile_manipulator
```

未经用户明确要求，不得修改：

```text
~/isaac/projects/CarNav
```

`CarNav` 可以作为只读参考，用于核对：

- Observation
- Action
- 坐标系
- 单位
- 机器人模型与真实安装关系
- 真机控制接口
- sim-to-real 接口
- 策略部署条件

如果某项任务确实需要同时修改两个仓库，必须由用户明确指定为“跨仓库联动修改”。

两个仓库分别进行 Git 管理，修改和提交也应分别处理。

---

## 2. 项目定位

`mobile_manipulator` 是移动机械臂课题中的 **Isaac Sim / Isaac Lab 仿真与学习工程**。

主要运行环境是开发机上的 Isaac 仿真环境。

本项目主要负责：

- 移动机械臂仿真模型与场景
- 桌边局部操作任务
- state / observation 设计
- action 接口
- 强化学习训练所需基础设施
- 仿真实验
- 策略训练与导出
- sim-to-real 接口设计与验证

同级的：

```text
~/isaac/projects/CarNav
```

是真实机器人 ROS 2 工程。

需要了解真实硬件接口时，可以读取 CarNav 源码作为依据，但默认不得修改。

---

## 3. 与 CarNav 实车工程的职责边界

两个工程承担不同阶段和不同环境中的职责。

### `mobile_manipulator`

负责：

```text
Isaac Sim / Isaac Lab
    ↓
桌边局部操作场景
    ↓
策略训练与仿真实验
    ↓
模型 / 策略导出
```

仿真默认从：

> 机器人已经到达桌边操作区域

开始。

当前不要求在 Isaac 中重新完整实现：

- MID360
- Cartographer
- Nav2
- 实验室范围内的全局导航

### `CarNav`

负责真实机器人上的：

- 硬件 bring-up
- MID360
- Cartographer
- Nav2
- D435
- xArm
- 底盘控制
- 策略部署
- 真机抓取任务

两个工程后续真正需要对齐的是 sim-to-real 接口，包括：

- Observation
- Action
- 坐标系
- 单位
- 时序与控制频率
- 终止条件
- 机器人几何和安装关系

不要为了让仿真系统在软件组件上与实车完全一致，而主动复制与当前研究问题无关的真实机器人基础设施。

---

## 4. 文档规则

项目自建说明文档默认使用中文。

以下内容可以保留英文：
- API、类名、函数名、变量名
- 文件名
- CLI 命令
- JSON key
- frame / joint 名称
- 标准技术术语

已有中文文档继续使用中文。
新建项目文档不要默认写成英文。

项目根目录的项目说明文档只保留：

- README.md
- COMMAND.md

AGENTS.md 作为 Codex 项目规则文件保留在根目录。

其他项目文档统一放入：

docs/

其中：

docs/version_log/

专门保存开发历史、阶段记录和历史验收文档。

其他文档根据实际类型在 docs/ 下建立最少量的分类目录。
不要为了目录结构提前创建大量空目录。

移动文档后必须同步更新仓库内相关 Markdown 链接和路径引用。

---

## 5. 先检查现有实现

本机严格禁止同时运行多个 Isaac Sim 实例。启动前必须在宿主进程空间确认没有已有实例；停止后必须确认进程完全退出，才可启动下一次。沙箱内的进程检查或停止结果不能作为宿主 GUI 已退出的证据。

修改代码前先阅读相关代码和已有文档。

不要根据文件名、经验或假设直接重写已有功能。

如果代码与文档存在冲突：
先确认实际运行行为，再进行最小修改。

### COMMAND.md 与用户入口

COMMAND.md 只记录用户直接操作项目所需的命令，命令入口应位于 `launch/`。
`tools/` 和 `tests/` 属于开发、诊断和自动验收，默认不写入 COMMAND.md；用户明确要求的独立 Isaac 运行环境诊断可作为排障入口例外列出。
人工操作型 entry script 应优先放在 `launch/` 下合适的子目录。

### 新会话主机检查与 Physics Device 选择

本项目使用可移动 Ubuntu，可能运行在笔记本或不同的实验室服务器。**每个新的 Codex 会话，首次启动 Isaac 前**，在实际宿主机上做一次轻量只读检查；同一会话内不必每次重复，换机、重启或资源异常时再检查：

```bash
nvidia-smi --query-gpu=index,name,pci.bus_id,display_active,memory.total,memory.free,utilization.gpu --format=csv,noheader,nounits
free -h
swapon --show
printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-<not set>}"
```

**三台已知设备的默认选择（核对实际显卡、编号与可用资源后执行，不按主机名或上次会话推断）：**

| 设备 | 本项目默认 Physics Device | 已知注意事项 |
| --- | --- | --- |
| 用户笔记本：RTX 2060 Laptop 6GB | 显式 `--device cpu` | GUI、Camera、人工遥控和场景开发按 CPU Physics 启动；CPU Physics 不代表禁用 GPU 渲染。轻量无 Camera headless CUDA 诊断仅在任务明确要求时另行授权。 |
| 实验室较弱服务器：双 RTX 3070 Ti，每张 8GB | **GUI 默认 `--device cuda:1`** | 已实测 GPU 1（PCI 67:00.0）承担活动显示输出，`cuda:1` GUI 视觉验收 PASS；`cuda:0` 曾在 Vulkan presenting queue/swapchain 初始化时退出码 139，场景尚未加载。不能因为 GPU 0 空闲显存更多就自动选它。 |
| 实验室较强服务器：双 RTX 3090，每张 24GB | 默认 `--device cuda:0` | 这是已验证的本机默认选择；换显示接线、驱动、显卡枚举顺序或运行条件后，重新核对，不能盲目套用。 |

- 上表是**当前已知机器的默认选择，而不是对所有计算机或任务的永久硬编码**。若设备识别、显卡索引、显示输出或资源状态与记录不符，先报告并核实再启动；其他/未识别硬件根据实际情况决定。
- 明确区分 Physics 与 RTX/Vulkan 设备：`--device cpu/cuda:N` 传到实际 SimulationCfg；`--render-gpu N` 独立选择渲染设备，经公共启动层转为 Kit activeGpu。底层 AppLauncher 默认把两者设为同一编号，因此多 GPU GUI 应显式配置渲染卡。不要从 PyTorch 编号直接推断显示 GPU，须核对 PCI/显示与 Kit 枚举。历史 GPU 0 GUI 失败不证明 CUDA 计算故障。
- 启动参数明确写 `--device cpu` 或 `--device cuda:N`；核对 `CUDA_VISIBLE_DEVICES` 是否造成索引重映射，避免将 PCI/物理编号与进程可见 CUDA 编号混淆。不得静默更改该环境变量绕过设备选择规则。
- 多 GPU 服务器 GUI 保留已验证的单渲染 GPU 参数：`--device cuda:1 --render-gpu 1 --kit_args="--/renderer/multiGpu/enabled=false"`（双 3070 Ti 已验证组合；单 GPU 不套用编号 1）。CPU Physics + GPU 1 渲染用 `--device cpu --render-gpu 1`。公共启动层缺省补充 single-GPU，保留已有 Kit 参数，冲突报错；也接受原 `--/renderer/activeGpu=1` 显式形式。这不等于关闭 CUDA Physics，也不能关闭系统 IOMMU。
- 双 RTX 3070 Ti 服务器已在 BIOS 关闭 VT-d，后续 Kit 日志实测 `IOMMU is disabled.` 且无原模态弹窗；换机或 BIOS 再变更时应重新核实。即使只出现 ACPI `DMAR` 表信息，也不能据此直接断言 IOMMU 正在工作。Codex 不得自行修改 BIOS、GRUB、驱动或内核启动参数。
- CPU/CUDA 初始化失败、GUI Vulkan 初始化失败或资源不足时，先保存日志并报告，不得静默切换 GPU、退回 CPU 后声称原设备验收通过，也不要反复重跑高负载任务。
- 开始任务时简要说明当前设备、GPU 与可用显存、本轮推荐/实际 Device。硬件检查不等于运行性能基准测试。

**宿主机异常保护：** 若最近发生重复黑屏、强制关机、USB 枚举错误或磁盘 I/O 异常，先只读核对系统盘挂载和相关日志，确认外置启动盘不存在可疑断连风险后再启动 Isaac。不得在系统运行时拔插、重置或解绑正在承载 `/`、`/home` 的设备；不得自行通过高负载测试复现故障。

- 启动异常先用 `tools/diagnostics/check_isaac_runtime.py` 隔离 App、SimulationContext、Reset、刚体步进，记录退出状态；不反复盲启机器人任务，不擅自升级驱动、CUDA、PyTorch 或 Isaac。未确认的 shader 等待原因不得写成永久硬件限制。
- 可视化验收应保留实际可查看的场景/RGB/深度图片及对应数据，明确人工确认与自动检查的范围；不能仅凭日志声称画面正常。

### 最小充分测试（Minimum Sufficient Testing）

根据**实际修改与直接依赖的影响范围**选择测试，不以测试数量衡量质量：

- 文档/注释：相应静态检查；单个函数或诊断脚本：相关定向测试；共享控制/安全执行层：相关单元测试与必要的定向集成测试。
- 不默认重跑全部单元测试、全部 Mission 或完整 CPU/CUDA 双端回归。关键阶段结束、共享底层影响面较大或正式发布时，才根据风险选择必要的扩展回归。
- 未受后续修改影响且环境可比的有效 PASS 证据可以复用，并注明来源；旧规则下的 PASS 不能替代新规则本身的验证。
- 测试前列出最小测试集合及大致次数/时限。失败后先查日志、修复原因，只重测受影响部分；避免因诊断路径、采样或输出格式错误重复启动完整 Isaac/Mission。
- 超时、系统资源异常或宿主不稳定时停止新增仿真，输出已有证据与 PARTIAL/NOT RUN，不编造 PASS，不为了验收反复高负载运行。

---

## 6. 不要主动扩大任务范围

优先完成当前任务要求。

当前阶段以 RL-ready infrastructure 和 state/action interface 为终点；未经用户明确要求，不接入具体 RL 算法、训练框架或最终 reward。

不要因为当前功能可以继续扩展，就自动加入：

- ROS2
- cuRobo
- MoveIt
- RL
- domain randomization
- 复杂框架
- 高保真碰撞仿真

除非当前任务明确需要。

---

## 7. 保持已冻结的 Common Action

未经用户明确批准，不得修改：

Base:
[vx, vy, wz]
body frame
m/s, m/s, rad/s

Arm:
q_cmd[6]
absolute joint position
rad
xarm_joint1 ... xarm_joint6

Gripper:
g_cmd ∈ [0,1]
0 = closed
1 = open

Backend 实现不得改变这些公共接口语义。

---

## 8. 保护 Foundation

Base、Arm、Gripper 及已有 Beta 验收已经形成基础基线。

新任务出现问题时，不要为了让测试通过而随意修改：

- actuator 参数
- joint limits
- gripper mimic
- robot URDF / USD
- physics tuning
- 已有 Beta acceptance 条件

如果确认 Foundation 本身存在 blocker，
先报告原因和证据，再决定是否修改。

---

## 9. 采用最小工程实现

本课题优先考虑：

- 稳定
- 可验证
- 简单
- 能支持后续实验

不要为了“更真实”或“架构更完整”主动复杂化。

尤其碰撞问题：
只做到当前课题所需的安全约束和必要物理接触。

不要主动建设完整高保真碰撞系统。

任务真正需要的接触，例如：

- gripper 与物体
- 物体与桌面

应保留正常物理接触。

---

## 10. 禁止为了 PASS 制造假结果

除非任务明确要求，否则不要通过以下方式制造成功：

- teleport manipulated object
- 把物体 parent 到 gripper
- 临时 fixed constraint
- 每帧同步物体位置
- 关闭物体重力
- 关闭任务必要 collision
- 偷偷移动目标到更简单的位置

如果使用简化方法，必须明确说明。

---

## 11. Git 安全

开始任务时检查：

git status
git diff --check

不得未经用户允许执行：

git reset
git restore
git checkout .
git clean
git stash

不得丢失现有工作区修改。

默认不要自动执行：

git add
git commit
git tag

任务结束时再次执行：

git diff --check
git status

---

## 12. 最终回复

Codex 最终回复默认使用中文。

如果用户提供了固定的最终报告格式，
必须按该格式输出，不要自行改成自由格式总结。