# 第一轮论文开源代码工程可复现性调研报告

- **日期**：2026-12-18
- **调研目标**：在决定第一批正式复现论文前，独立核查 6 个代表性 6-DoF 抓取候选生成方法与 3 个代表性主动感知/移动操作决策方法的官方开源仓库、运行依赖、预训练权重、算力/显存边界、夹爪与坐标系差异以及与当前 Isaac Sim 4.5 / xArm6 平行夹爪平台的工程适配风险。
- **调研边界**：
  - 本轮仅做工程可复现性核查，不重复此前已完成的宏观学术综述（见 [20261217_independent_direction_and_literature_review.md](20261217_independent_direction_and_literature_review.md) 与 [20261217_active_retrieval_scene_review.md](20261217_active_retrieval_scene_review.md)）。
  - 本轮不修改 `env_isaaclab` 核心依赖、不正式安装外部算法、不下载未选定的大体积权重，亦不替评审方自行选定最终复现名单。
  - **显存与硬件基线**：实验室主力卡为 **单卡 8 GB（RTX 3070 Ti）**，个人开发机为 **RTX 2060（6 GB）**；未来实车推理端为无独显 Intel NUC。
  - **严格区分 4 种复现级别**：
    - `L-Full`（原论文完整复现：含其原训练/仿真管线或原框架全流程）
    - `L-Pretrained`（官方预训练权重零样本/跨平台推理接入，独立进程/Conda 隔离）
    - `L-Adapt`（保留核心算法逻辑的跨平台 Isaac Sim 适配）
    - `L-Mech`（仅参考核心原理在当前平台自行实现的机制对照）

---

## 一、全局工程可复现性速览对比表

| 方法 | 类别 | 官方仓库 | 开源度 / 许可 | 官方预训练权重 | 核心框架与高危依赖 | 独立 Conda / 子进程隔离 | 显存需求（官方 / 估计） | 单卡 8 GB 推理 | 适配当前 Isaac 平台难度 | 建议可行复现级别 | 预计工程量（含联调） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Contact-GraspNet** | 6-DoF 点云抓取 | [NVlabs/contact_graspnet](https://github.com/NVlabs/contact_graspnet)（及社区 PyTorch 版 `elchun/contact_graspnet_pytorch`） | 官方全开源 / NVIDIA Non-Commercial | **有**（Google Drive） | 官方 TF 2.2 + CUDA 11.1 + `pointnet2 tf_ops`；社区 PyTorch 3.9+ | **强建议独立环境/子进程** | 官方建议推理 `≥8 GB`（训练 `≥24 GB`）；单帧稀疏点云实估 `2–4 GB` | **可行**（注意与 Isaac 显存错峰或放 GPU 0/1 分卡） | **中**（核心难点为旧 TF/CUDA 编译与 Panda 掌基坐标系转换） | `L-Pretrained`（优先测社区 PyTorch 权重等价性或 TF Docker/Conda 隔离） | 2–4 天 |
| **GraspNet Baseline** | 6-DoF 点云抓取 | [graspnet/graspnet-baseline](https://github.com/graspnet/graspnet-baseline) + [graspnetAPI](https://github.com/graspnet/graspnetAPI) | 全开源 / CC BY-NC 4.0（非商） | **有**（含 **RealSense D435** 与 Kinect 权重） | PyTorch + 自编译 CUDA `pointnet2` & `knn`（CUDA 12 需打补丁或用升级 Fork） | **可行且推荐** | 官方未明标精确下限；估计推理 `1.5–3 GB`（20k 点） | **容易** | **低–中**（自带 D435 权重！需对齐 `graspnetAPI` 17 维坐标/深度定义与 88 mm 夹爪） | `L-Pretrained` | 1.5–3 天 |
| **Graspness (GSNet)** | 6-DoF 稀疏卷积抓取 | 无独立原版官方纯开源包，主流为 [rhett-chen/graspness_implementation](https://github.com/rhett-chen/graspness_implementation)（原班核心演进至 AnyGrasp） | 社区复现开源（具体见 repo LICENSE） | 需核实社区权重可用性/或基于 GraspNet-1B 自训 | PyTorch 1.8 + CUDA 11.1 + **`MinkowskiEngine v0.5.4`** + `pointnet2` + `knn` | **必须独立 Conda** | 估计推理 `2–4 GB`（稀疏体素随分辨率涨） | **可行**（编译门槛高于显存门槛） | **中高**（`MinkowskiEngine` 在新 GCC/CUDA 下编译痛点大，且实车 NUC 不可用） | `L-Pretrained`（若权重失效则退化为高成本自训） | 3–5 天 |
| **VGN** | 体素 TSDF 抓取 | [ethz-asl/vgn](https://github.com/ethz-asl/vgn) | 全开源 / 学术开源许可（见 repo LICENSE，ETH ASL 惯用 MIT） | **有**（含 `vgn_conv` / `GIGA` 仓库亦附带 VGN 权重） | 纯 PyTorch 3D CNN + Open3D（无自定义 CUDA 算子！ROS 仅用于真机） | **极易隔离，甚至可直接兼容当前 PyTorch** | 极低；40³ TSDF 推理估计 `< 0.5 GB`（甚至可 CPU 推理） | **极容易** | **低**（但工作区硬绑定 `30×30×30 cm` = `6×finger_depth` 且偏桌面顶视，货架侧入需显式裁框/旋转对齐） | `L-Pretrained` + `L-Adapt` | 1–2 天 |
| **GIGA** | 隐式几何 + TSDF 抓取 | [UT-Austin-RPL/GIGA](https://github.com/UT-Austin-RPL/GIGA) | 全开源 / 学术开源许可（见 repo LICENSE） | **有**（仓库 `data/models/` 或发布链接含 GIGA / GIGA-Aff / VGN） | PyTorch + Open3D + `torch-scatter` + 轻量 `convonet_setup.py` Cython 扩展 | **极易独立 Conda** | 估计推理 `1–2 GB` | **极容易** | **低–中**（同样受 `30 cm` 立方体 TSDF 局部裁剪与桌面分布偏移限制，需验证货架侧视角表现） | `L-Pretrained` + `L-Adapt` | 2–3 天 |
| **AnyGrasp** | 工业级 6-DoF 抓取 SDK | [graspnet/anygrasp_sdk](https://github.com/graspnet/anygrasp_sdk) | **核心闭源二进制（`gsnet.so`）** + 逐机 License 人工审批 | **有**（随 SDK / 授权分发） | PyTorch + **`MinkowskiEngine v0.5.4`**（支持 Python 3.6–3.14 / CUDA 11–13） | **必须独立 Conda + 逐机授权** | 估计推理 `2–4 GB` | **可行**（前提是拿到机器 Feature ID 授权） | **中**（API 极其简洁，但闭源不可改结构/不可训、换机需重申 License、学术可复现性受限） | `L-Pretrained`（仅作强黑盒上限对照） | 1–2 天（不含 License 审批等待） |
| **Breyer Active Grasp** | 闭环 NBV + 抓取 | [ethz-asl/active_grasp](https://github.com/ethz-asl/active_grasp) | 全开源 / **MIT** | 复用 VGN 预训练权重 + 仓库场景资产 | **强耦合 Ubuntu 20.04 + ROS Noetic + MoveIt + TRAC-IK + franka_ros** | 核心 NBV 算法可抽离纯 Python，整仓无法直接跑于 Ubuntu 22.04 | 同 VGN（`< 1 GB`） | **极容易**（抽离后） | **中**（不能照搬 ROS Noetic 壳；核心 TSDF 信息增益 + VGN 闭环 NBV 逻辑清晰，极易适配为固定底盘对照） | `L-Adapt`（抽离核心算法接入当前 Isaac） | 3–5 天 |
| **ActPerMoMa** | 移动操作主动感知 | [pearl-robot-lab/ActPerMoMa](https://github.com/pearl-robot-lab/ActPerMoMa) | 全开源 / **BSD-3-Clause** | 部分需核查神经感知组件（与同组 NeuGraspNet 关联） | **Isaac Sim `2023.1.0-hotfix.1`** + OmniIsaacGymEnvs + Pinocchio（需改 kit 禁 lula）+ `iROSA-lab/mushroom-rl` | 整仓需旧版 Isaac Sim 2023.1，**严禁混入当前 Isaac Sim 4.5** | 官方要求 RTX GPU + **`≥32 GB` 内存**；估计整仓显存 `6–10 GB` | 整仓在 8 GB 卡较紧；抽离核心规划逻辑可运行 | **高**（版本跨代 Isaac 2023.1 -> 4.5、双臂 TIAGo++ 与当前单臂 xArm6 差异大） | `L-Mech` 或 `L-Adapt`（抽离后退时域路径效用算法） | 5–10 天（抽离核心）；整仓迁移不推荐 |
| **COMPASS** | 受限空间主动感知与操作规划 | [LC-Robot/COMPASS](https://github.com/LC-Robot/COMPASS) | 开源代码已公开（ICRA 2026，具体 LICENSE 需现场拉仓确认） | 无重型学习权重（偏几何/采样规划：近场扫描 + MUE-RRT） | Python + **ROS / MoveIt**（部分脚手架含旧 ROS 接口，需现场核查 `package.xml`） | 核心 MUE-RRT 规划逻辑可独立 Python 抽离 | 几乎无显存开销（纯 CPU 几何/规划） | **极容易** | **中高**（ROS/MoveIt 紧耦合；且核心假设为受限空间多视角主动探测+固定臂操作，可作固定底盘受限规划强对照） | `L-Adapt` / `L-Mech`（抽离 MUE-RRT + 近场扫描） | 4–7 天 |

---

## 二、逐方法详细工程核查（13 项逐条记录）

### A. 六类 6-DoF 抓取候选生成方法

#### 1. Contact-GraspNet（ICRA 2021）
1. **原论文与官方代码**：Sundermeyer et al., *Contact-GraspNet: Efficient 6-DoF Grasp Generation in Cluttered Scenes* (ICRA 2021)；官方 [NVlabs/contact_graspnet](https://github.com/NVlabs/contact_graspnet)；社区 PyTorch 移植代表 `elchun/contact_graspnet_pytorch` / `cgn-pytorch`。
2. **开源程度与许可**：官方完整开源推理与训练代码，**NVIDIA Source Code License – Non-Commercial**（仅限非商用科研）。
3. **预训练权重**：**有**，README 提供 Google Drive 官方 checkpoint（含单视角局部点云 6-DoF 模型）。
4. **Python / 框架 / CUDA**：官方要求 **Python 3.7 + TensorFlow 2.2 + CUDA 11.1**（与当前 Ubuntu 22.04 + CUDA 12 / PyTorch 环境严重错代）；社区 PyTorch 版支持 Python 3.9+ / PyTorch 2.x，但需核验权重转换精度是否与官方一致。
5. **特殊算子 / 复杂依赖**：官方需编译 `pointnet2` 的 TensorFlow C++/CUDA custom ops（在新显卡 sm_86 RTX 3070 Ti + CUDA 12 上编译风险高，通常需要独立旧版 Docker/Conda 镜像）。
6. **独立 Conda / 子进程运行**：**完全可以且强烈建议**通过独立子进程（stdin/JSON 或本地 socket/文件交换点云与候选 JSON）与 Isaac Sim 4.5 解耦。
7. **显存需求**：官方 README 标注推理建议 `≥8 GB`、训练 `≥24 GB` + `≥64 GB` 内存；单帧 20k 点推理实际峰值估计 `2–4 GB`（未实测，待选定后实跑确认）。
8. **单卡 8 GB 推理可行性**：**可行**，但与 Isaac Sim 同跑时建议双卡分卡（服务器 GPU 1 渲染、GPU 0 跑网络推理）或 CPU PhysX + 单卡分时。
9. **输入要求与输出格式**：输入为相机系局部深度点云（`N×3`，可选目标 2D 掩膜实现 target-driven 过滤——**天然契合我们的单目标分割任务！**）；输出为 `SE(3)` 4×4 矩阵集合 + `scores` + `contact_pts` + `openings`（米）。
10. **夹爪差异**：训练基于 **Franka Panda**（`max_opening = 80 mm`，`gripper_depth ≈ 103.4 mm` 掌基到指尖，局部系 **`Z = approach, X = closing`**，原点在 **Panda 掌基**而非指尖中点！）。我们的 xArm6 平行夹爪为 `max_opening = 88 mm`（规划上限 `80 mm`）、`Z = approach, Y = closing`、`link6` 到指尖 `162 mm`（有效指长仅 `~59 mm`），**必须做 `90°` 绕 Z 轴旋转 + 沿 `+approach` 的掌基→指尖中心平移 + 有效指长/掌部二次防碰检查**。
11. **Isaac Sim 适配难度**：**中**（接口天然简洁，核心风险在 TF 2.2 遗留环境或社区 PyTorch 权重一致性核验）。
12. **任务假设公平性差异**：在 ACRONYM 桌面合成杂乱场景训练，**无货架顶板/侧壁训练分布**；模型本身输出的是“几何抗滑抓取”，不包含“持物水平出架”约束，需由我方统一 `GraspPlanner6D` 过滤顶板碰撞与出架可行性。
13. **工作量与主要风险**：**2–4 天**；主要风险是 TF 2.2 + CUDA 11.1 在 RTX 3070 Ti 上的编译兼容与货架顶板/侧壁点云干扰（可通过保留货架局部上下文点云+目标掩膜过滤缓解）。

#### 2. GraspNet Baseline（CVPR 2020）
1. **原论文与官方代码**：Fang et al., *GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping* (CVPR 2020)；官方 [graspnet/graspnet-baseline](https://github.com/graspnet/graspnet-baseline) + [graspnet/graspnetAPI](https://github.com/graspnet/graspnetAPI)。
2. **开源程度与许可**：全开源，`graspnetAPI` 为 **CC BY-NC 4.0**（非商科研可用）。
3. **预训练权重**：**有**，官方 Google Drive 提供 **RealSense D435**（推荐！）与 Azure Kinect 两套实采权重。
4. **Python / 框架 / CUDA**：原生为 PyTorch + Python 3.7–3.8 + CUDA 10/11；社区存在适配 Python 3.10+ / PyTorch 2.x / CUDA 12 的补丁与升级 Fork（主要修 `c10::cuda::CUDACachingAllocator` 头文件命名空间）。
5. **特殊算子 / 复杂依赖**：需本地编译 `pointnet2` 与 `knn` 两个轻量 PyTorch CUDA 扩展（比 `MinkowskiEngine` 简单得多），无 ROS/MoveIt 强依赖。
6. **独立 Conda / 子进程运行**：**完全可行**，推荐独立轻量 Conda 环境通过标准子进程推理，避免污染 `env_isaaclab`。
7. **显存需求**：官方未列精确推理显存表；PointNet++ 单帧 20,000 点前向实估 **`1.5–3 GB`**。
8. **单卡 8 GB 推理可行性**：**容易**（在 3070 Ti 8 GB 与 2060 6 GB 上均具备推理余量）。
9. **输入要求与输出格式**：输入相机系单帧点云 + workspace mask（可无缝复用我方目标/工作区掩膜）；输出 `graspnetAPI` 17 维 `GraspGroup`（`score, width, height, depth, R(3×3), t(3), obj_id`）。*注：正式接入时必须用其 `plot_gripper_pro_max` / `to_open3d_geometry()` 对着 Isaac 可视化实测确认 `X/Y/Z` 轴向与 `depth` 偏移，严禁凭文档假设直接送入执行器！*
10. **夹爪差异**：GraspNet-1B 默认夹爪最大宽度 **`100 mm`**（比我方 `88 mm` / 规划 `80 mm` 宽 `12–20 mm`），且 `depth ∈ [0.01, 0.04] m` 为相对抓点深度；适配时必须按 `width <= 0.080 m` 过滤并精确换算 `tcp_offset_z`。
11. **Isaac Sim 适配难度**：**低–中**（自带 RealSense D435 实采权重、无 MinkowskiEngine、输出结构高度规范，是**最稳妥的传统深度学习点云抓取基线候选之一**）。
12. **任务假设公平性差异**：同样在桌面俯视/斜视杂乱堆叠（含大量 YCB 物体！）上训练——**注意潜在数据重叠**：GraspNet-1Billion 训练集本身包含多个 YCB 物体，评测时必须明确披露“哪些 YCB 目标在 GraspNet-1B 见过、哪些未见”，防止将见过物体的记忆误当成未见泛化！
13. **工作量与主要风险**：**1.5–3 天**；主要风险为 CUDA 12 编译小补丁、以及桌面俯视训练分布迁移到货架低平侧视时的视角偏移。

#### 3. Graspness / GSNet（ICCV 2021）
1. **原论文与官方代码**：Wang et al., *Graspness Discovery in Clutters for Fast and Accurate Grasp Detection* (ICCV 2021)；主流开源实现为 [rhett-chen/graspness_implementation](https://github.com/rhett-chen/graspness_implementation)（原团队核心代码后续演进并闭源整合至 `anygrasp_sdk`）。
2. **开源程度与许可**：社区/作者衍生开源实现（具体许可待拉仓核验 `LICENSE`）；注意并非原论文一键官方维护仓。
3. **预训练权重**：部分镜像/网盘存在第三方训练权重，稳定性不如 `graspnet-baseline`，若失效需下载 GraspNet-1B 大数据集自行训练。
4. **Python / 框架 / CUDA**：要求 Python 3.7–3.8 + PyTorch 1.8 + CUDA 11.1 + **`MinkowskiEngine v0.5.4`** + `pointnet2` + `knn`。
5. **特殊算子 / 复杂依赖**：**`MinkowskiEngine`（3D 稀疏卷积 CUDA 扩展）是最大工程风险点**（依赖 OpenBLAS、对 GCC/CUDA 版本极敏感，且与 `AGENTS.md` 中未来实车无独显 NUC 约束冲突）。
6. **独立 Conda / 子进程运行**：**必须独立 Conda**（严禁装入 `env_isaaclab`）。
7. **显存需求**：未见官方统一显存表；稀疏 3D UNet 在 `voxel_size = 5 mm` 下推理估计 **`2–4 GB`**。
8. **单卡 8 GB 推理可行性**：**可行**，瓶颈在环境编译而非显存。
9. **输入与输出格式**：与 `graspnet-baseline` 同源（相机系点云 -> 17 维 `GraspGroup`）。
10. **夹爪差异**：同 `graspnet-baseline`（`100 mm` 上限 -> 我方 `80 mm` 过滤与帧对齐）。
11. **Isaac Sim 适配难度**：**中高**（主要卡在 `MinkowskiEngine` + 旧 PyTorch 1.8 + 第三方权重核验）。
12. **任务假设公平性差异**：同 `graspnet-baseline`（桌面数据、含 YCB 重叠物体，无货架顶板/出架约束）。
13. **工作量与主要风险**：**3–5 天**；若优先测 GraspNet 体系，工程性价比上 `graspnet-baseline`（无 MinkowskiEngine）或 `AnyGrasp`（若可获授权）明显高于手动折腾旧版 `graspness_implementation`。

#### 4. VGN（CoRL 2020）
1. **原论文与官方代码**：Breyer et al., *Volumetric Grasping Network: Real-time 6 DOF Grasp Detection in Clutter* (CoRL 2020)；官方 [ethz-asl/vgn](https://github.com/ethz-asl/vgn)（GIGA 仓库亦内含 VGN 完整实现与模型）。
2. **开源程度与许可**：完整开源（ETH ASL 学术开源，待拉仓核验根 `LICENSE`）。
3. **预训练权重**：**有**（官方与 GIGA 仓库均提供 `pile / packed` 两种场景的预训练权重，其中 **`packed` 直立日用品布局与货架直立物体高度接近！**）。
4. **Python / 框架 / CUDA**：纯 **PyTorch 3D CNN + Open3D**，Python 3.7–3.10 均极易适配，**零自定义 CUDA 算子**！
5. **特殊算子 / 复杂依赖**：**无自定义 CUDA 算子**；ROS/MoveIt 仅用于其真机演示脚本，核心 `vgn.detection` 可完全脱离 ROS 纯 Python 运行！
6. **独立 Conda / 子进程运行**：极易独立 Conda 运行，甚至有望在最小依赖下零冲突调用。
7. **显存需求**：40³ 体素轻量 3D CNN，推理显存估计 **`< 0.5 GB`**（甚至纯 CPU 毫秒级可跑，**唯一天然兼容未来实车 Intel NUC 的学习型抓取基线之一**！）。
8. **单卡 8 GB 推理可行性**：**极容易**（笔记本 2060 6 GB 亦可秒跑）。
9. **输入与输出格式**：输入为 **`40×40×40` 截断符号距离场（TSDF）**，对应 **`30×30×30 cm`** 局部立方体（固定 `size = 6 × finger_depth = 0.30 m`，可通过 Open3D 从多视角 RGB-D 深度图直接积分——**天然支持多视角融合！**）；输出每体素抓取质量、四元数姿态、宽度（`Z = approach, Y = closing`，原点在指尖中点）。
10. **夹爪差异**：原设计针对 **Franka Panda**（`finger_depth = 0.05 m`, `max_opening_width = 0.08 m`），与我方平行夹爪（有效指深 `~0.059 m`、规划上限 `0.08 m`、且同样 `Z = approach, Y = closing`！）**几何最接近、转换最自然**！
11. **Isaac Sim 适配难度**：**低**（多视角深度图 -> 以目标粗位置为中心的 `30×30×30 cm` Open3D TSDF -> VGN 推理 -> 统一 `GripperFrameAdapter` -> `GraspPlanner6D`）。
12. **任务假设公平性差异**：① `30 cm` 局部工作区比货架小，必须以“观测目标质心估计”为锚点动态放置 TSDF 框（不能偷用目标 GT 位置！）；② VGN 训练集以桌面俯视为主，对货架低平侧入（`pitch = 65–90°`）与高物体（`>20 cm`）可能存在分布偏移；③ 同时它是 `Breyer Active Grasp` 的原生抓取底座，复现 VGN 具有“一举两得”的价值。
13. **工作量与主要风险**：**1–2 天**；主要风险为桌面→货架视角分布偏移及 `30 cm` 框锚定对目标掩膜初始估计的敏感度。

#### 5. GIGA（CVPR 2021）
1. **原论文与官方代码**：Jiang et al., *Synergies Between Affordance and Geometry: 6-DoF Grasp Detection via Implicit Representations* (RSS 2021)；官方 [UT-Austin-RPL/GIGA](https://github.com/UT-Austin-RPL/GIGA)。
2. **开源程度与许可**：完整开源（学术开源许可，待拉仓核验 `LICENSE`）。
3. **预训练权重**：**有**（官方提供 `GIGA`、`GIGA-Aff` 与 `VGN` 在 `pile/packed` 上的全部预训练模型）。
4. **Python / 框架 / CUDA**：PyTorch + Open3D + `torch-scatter` + ConvONets 轻量 Cython 扩展（`scripts/convonet_setup.py build_ext --inplace`），无复杂自定义 CUDA kernel。
5. **特殊算子 / 复杂依赖**：需安装与 PyTorch/CUDA 版本匹配的 `torch-scatter` wheel（若装在独立 Conda 中非常稳定）。
6. **独立 Conda / 子进程运行**：**极易隔离**。
7. **显存需求**：估计单次 TSDF 编码 + 连续点查询推理 **`1–2 GB`**。
8. **单卡 8 GB 推理可行性**：**极容易**。
9. **输入与输出格式**：与 VGN 完全一致（`30×30×30 cm` 40³ TSDF 输入；可在任意连续 3D 坐标查询抓取质量、姿态与宽度，天然突破 VGN 离散体素栅格限制，且附带**隐式占用补全**能力——**对局部遮挡背面的几何补全极具研究价值！**）。
10. **夹爪差异**：同 VGN（Franka Panda `finger_depth = 0.05 m`, `max_opening = 0.08 m`，与我方最接近）。
11. **Isaac Sim 适配难度**：**低–中**（可与 VGN 共用同一套 Open3D TSDF 积分与 `GripperFrameAdapter` 管线！）。
12. **任务假设公平性差异**：同 VGN（`30 cm` 局部框需以在线估计锚定；`packed` 预训练分布偏桌面俯视）。
13. **工作量与主要风险**：**2–3 天**（若已接入 VGN，增量仅 ~1 天）；风险在于 `torch-scatter` 版本匹配及货架顶板在 TSDF 中的截断处理（建议 TSDF 框顶面不高于货架顶板内侧或保留顶板体素占用）。

#### 6. AnyGrasp（T-RO 2023）
1. **原论文与官方代码**：Fang et al., *AnyGrasp: Robust and Efficient Grasp Perception in Spatial and Temporal Domains* (T-RO 2023)；官方 [graspnet/anygrasp_sdk](https://github.com/graspnet/anygrasp_sdk)。
2. **开源程度与许可**：**部分闭源（核心 `gsnet.so` 为编译二进制）**，需按**具体机器 Feature ID 填写官方表单申请学术 License**（不可修改网络结构、不可微调训练、换电脑需重新申请）。
3. **预训练权重**：**有**（随官方授权包提供）。
4. **Python / 框架 / CUDA**：官方已持续更新支持 **Python 3.6–3.14** 与 **CUDA 11.x / 12.x / 13.x**、PyTorch 1.7.1+。
5. **特殊算子 / 复杂依赖**：强依赖 **`MinkowskiEngine v0.5.4`**（需 OpenBLAS，在 CUDA 12+ 下需使用社区适配分支或小修 C++ 头文件）。
6. **独立 Conda / 子进程运行**：**必须独立 Conda + 本机 License 文件**。
7. **显存需求**：估计推理 **`2–4 GB`**。
8. **单卡 8 GB 推理可行性**：**可行**（前提是先完成实验室服务器机器 ID 授权审批）。
9. **输入与输出格式**：输入相机系彩色点云 + 工作区边界；输出标准 `graspnetAPI` `GraspGroup`（自带抓点跟踪/碰撞滤波可选接口）。
10. **夹爪差异**：同 GraspNet（需按 `width <= 0.080 m` 过滤，并通过 `plot_gripper` 实测校验帧映射与我方 59 mm 有效指长）。
11. **Isaac Sim 适配难度**：**中**（SDK 调用本身简单，障碍在 `MinkowskiEngine` 编译与外部人工 License 审批周期）。
12. **任务假设公平性差异**：黑盒商业级预训练上限（含海量真实/YCB 级数据先验），**适合作为“外部强抓取上限参考”**，但因闭源不可改且不可在 NUC 无独显运行，不能替代开源可解释的学术对照。
13. **工作量与主要风险**：**1–2 天（不含官方 License 审批时间）**；主要风险为授权审批不确定性与 MinkowskiEngine 编译报错。

---

### B. 三类主动感知与移动操作决策方法

#### 7. Breyer Active Grasp（IROS 2022）
1. **原论文与官方代码**：Breyer et al., *Closed-Loop Next-Best-View Planning for Target-Driven Grasping* (IROS 2022)；官方 [ethz-asl/active_grasp](https://github.com/ethz-asl/active_grasp)。
2. **开源程度与许可**：全开源，**MIT License**。
3. **预训练权重**：复用 VGN 预训练权重 + 仓库提供的场景资源。
4. **Python / 框架 / CUDA**：原仓为 **Ubuntu 20.04 + ROS Noetic + Python 3.8 + PyTorch**。
5. **特殊算子 / 复杂依赖**：整仓强耦合 **ROS Noetic + MoveIt + TRAC-IK + `franka_ros` + `realsense2_camera`**，无法直接原生运行于当前 Ubuntu 22.04 + Isaac Sim 4.5。
6. **独立 Conda / 子进程运行**：无需跑整套 ROS Noetic；其核心 **TSDF 体素射线投射信息增益（Target-ROI IG）+ VGN 抓取质量停观判据** 为纯 Python/NumPy/PyTorch 逻辑，可直接抽离移植。
7. **显存需求**：同 VGN（`< 1 GB`）。
8. **单卡 8 GB 推理可行性**：**极容易**。
9. **输入与输出格式**：输入腕部 D435 RGB-D + 目标 2D 掩膜 + 相机位姿 -> 更新 `40³` TSDF -> 在半球/可行视点集上评估 Target-ROI 信息增益，选择下一步视角或当最佳 VGN 抓姿质量超过阈值时停止观察并抓取。
10. **夹爪与机器人差异**：原论文为**固定底盘 Franka Panda + 腕部 D435**；与我方**单腕部 D435**传感器完全同构！极适合作为我方**固定底盘主动感知强对照**（`B3` 升级对照）。
11. **Isaac Sim 适配难度**：**中**（舍弃 ROS Noetic 运动规划壳，复用我方 `resolve_safe_viewpoints` + `GraspPlanner6D` + VGN 推理）。
12. **任务假设公平性差异**：原论文无移动底盘、假设无货架顶板阻挡半球视点、且无持物出架检查；适配至我方货架时，应在其可行视点集内提供相同候选视点预算，并保留其原生 IG 评分与停观阈值，严禁人为削弱。
13. **工作量与主要风险**：**3–5 天**（前提是先接入 VGN）；属于`L-Adapt`（跨平台核心算法适配）的**高性价比首选之一**。

#### 8. ActPerMoMa（RA-L / ICRA 2024）
1. **原论文与官方代码**：Jauhri et al., *Active-Perceptive Motion Generation for Mobile Manipulation*；官方 [pearl-robot-lab/ActPerMoMa](https://github.com/pearl-robot-lab/ActPerMoMa)。
2. **开源程度与许可**：全开源，**BSD-3-Clause License**。
3. **预训练权重**：部分路径规划与信息增益为解析/采样方法；神经隐式表面/抓取组件与同组 `NeuGraspNet` 联动（具体权重完整性需拉仓核实）。
4. **Python / 框架 / CUDA**：基于 **NVIDIA Isaac Sim `2023.1.0-hotfix.1`**（旧版 `OmniIsaacGymEnvs` 架构）、Pinocchio、定制版 `iROSA-lab/mushroom-rl`。
5. **特殊算子 / 复杂依赖**：**版本跨代风险极高**——依赖旧 Isaac Sim 2023.1（且 README 要求修改 `omni.isaac.sim.python.kit` 注释 `lula` 防与 Pinocchio 冲突），**严禁与当前 Isaac Sim 4.5 / Isaac Lab 环境混装**。
6. **独立 Conda / 子进程运行**：原仓需独立安装旧版 Isaac Sim 2023.1（工程代价极高）；建议仅抽离其**后退时域移动路径采样 + 路径沿程信息增益与可达性联合效用（Receding-Horizon Path Utility）**核心逻辑做跨平台适配。
7. **显存需求**：官方标注需要 RTX GPU + **`≥32 GB` 内存**（本机笔记本仅 15 GB 不可跑原仓，实验室服务器 64 GB 可承载）；原仓整跑显存估计 `6–10 GB`，抽离核心规划模块后显存可降至 `< 2 GB`。
8. **单卡 8 GB 推理可行性**：原仓在 8 GB 卡较吃紧；抽离后的核心算法在 8 GB 卡上完全可行。
9. **输入与输出格式**：输入为移动底盘位姿 + 机载相机 RGB-D + 占据/隐式重建地图 -> 采样多条底盘移动与观察候选路径 -> 平衡沿程信息增益（IG）、抓取可达性与运动代价。
10. **机器人与相机差异**：原论文使用 **TIAGo++（头部独立云台相机 + 移动底盘 + 机械臂）**，**观察与操作物理分离**；而我方为**单腕部相机**（观察与操作共用机械臂，底盘移动期机械臂需收纳，无法边走边任意摆头看货架内部）。
11. **Isaac Sim 适配难度**：**高**（原仓无法直接接入 Isaac Sim 4.5；必须以 `L-Adapt / L-Mech` 方式重写至我方动作接口）。
12. **任务假设公平性差异**：**存在核心硬件假设差异**——头部相机允许“边移动边连续建图”，适配单腕部相机时需改为“离散观察-移动停顿评估”或“移动后/前腕部安全视点组合评分”，需在实验对比中明确披露该传感器构型差异。
13. **工作量与主要风险**：抽离核心机制 **5–10 天**；不建议花费时间在旧版 Isaac Sim 2023.1 上整仓复现。

#### 9. COMPASS（ICRA 2026）
1. **原论文与官方代码**：Li et al., *COMPASS: Confined-space Manipulation Planning with Active Sensing Strategy* (ICRA 2026)；官方 [LC-Robot/COMPASS](https://github.com/LC-Robot/COMPASS)。
2. **开源程度与许可**：代码已公开，但具体根 `LICENSE`、`package.xml` 与精确 ROS 版本在网络检索中未完整露出，**需选定后拉取仓库现场核验**。
3. **预训练权重**：偏几何与采样规划框架（近场感知扫描 + MUE-RRT + 受限操作构型生成），不依赖重型端到端神经网络权重。
4. **Python / 框架 / CUDA**：Python + ROS / MoveIt（部分模块依赖 MoveIt `planning_scene` 与碰撞查询）。
5. **特殊算子 / 复杂依赖**：强依赖 **ROS + MoveIt**，无重型 CUDA 算子。
6. **独立 Conda / 子进程运行**：若直接复现原 ROS 壳需独立 ROS 环境；抽离其核心 **近场扫描 + MUE-RRT（操作效用引导探索树：耦合可操作度、遮挡信息增益与运动代价）** 为纯 Python 模块后，可直接对接我方 `GraspPlanner6D` 与 `UsdCollisionValidator`。
7. **显存需求**：几乎为零（纯 CPU 规划与体素查询）。
8. **单卡 8 GB 推理可行性**：**极容易**（甚至纯 CPU 即可运行）。
9. **输入与输出格式**：输入腕部 RGB-D 与当前局部占据栅格 -> 通过近场安全扫描 + MUE-RRT 规划兼顾信息增益、运动学可操作度与低运动代价的下一步腕部视点及抓取构型。
10. **机器人与相机差异**：原论文同样聚焦**受限空间 + 腕部主动感知**（与我方货架 + 腕部相机高度同构！），主要差异在于其面向固定机械臂而非移动底盘，且未显式覆盖底盘移动协同。
11. **Isaac Sim 适配难度**：**中高**（需先拉仓核验代码完整度与 ROS 耦合度，预计以 `L-Adapt / L-Mech` 将 MUE-RRT 核心对接到我方 `UsdCollisionValidator` + `ComfortRM4D`）。
12. **任务假设公平性差异**：固定底盘前提 -> 适合作为**固定底盘受限主动感知强对照**，或扩展其操作效用项作为移动基线参考。
13. **工作量与主要风险**：**4–7 天**；主要风险为仓库最新 commit 的完整度/文档完备度需拉仓实核。

---

## 三、工程可复现性初步分级（供用户与 Codex 决策参考，本轮不替评审方选定）

1. **最低工程阻力、最快可形成真实对比信号（1–3 天/个，零 MinkowskiEngine 雷区）**：
   - **体素/隐式路线**：**VGN**（1–2 天，纯 PyTorch 无自定义算子，自带 `packed` 权重，与我方 80 mm 平行夹爪高度同构，且直接支撑 `Breyer Active Grasp`）+ **GIGA**（2–3 天，共享 TSDF 管线且具备局部遮挡隐式补全）。
   - **点云路线**：**GraspNet Baseline**（1.5–3 天，自带 RealSense D435 官方权重，仅需轻量 `pointnet2/knn` 编译，需注意披露 YCB 重叠物）。
2. **中等工程阻力、需独立环境或外部前置条件（2–5 天/个）**：
   - **Contact-GraspNet**（官方 TF 2.2 老环境需隔离，或先核验社区 PyTorch 移植权重等价性；原生支持目标掩膜过滤）。
   - **Breyer Active Grasp**（抽离 ROS Noetic 壳，复用 VGN 与我方规划器，作为固定底盘闭环 NBV 强对照）。
   - **AnyGrasp**（仅需 1–2 天对接，但受限于逐机闭源 License 审批与 `MinkowskiEngine` 编译，且不可改结构）。
3. **较高工程阻力 / 需核心抽离重写（4–10 天/个）**：
   - **Graspness (GSNet)**（无独立官方包 + `MinkowskiEngine` + 权重稳定性待核）。
   - **COMPASS**（需先拉仓确认代码与 ROS/MoveIt 耦合度后抽离 MUE-RRT）。
   - **ActPerMoMa**（旧 Isaac Sim 2023.1 + 头部相机 TIAGo++，只能抽离后退时域路径效用算法做机制对照）。
