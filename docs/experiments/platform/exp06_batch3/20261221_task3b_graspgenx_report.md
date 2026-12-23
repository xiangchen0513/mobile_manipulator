# 任务 3B 实验报告：GraspGen-X 官方复现、自定义冻结平行夹爪适配与 `obs_replay_v1` 全量基准

- **日期**：2026-12-21
- **任务归属**：第三批任务 3B（3B.1 环境与许可核查 / 3B.2 官方参考验证 / 3B.3 冻结平行夹爪精确适配 / 3B.4 `obs_replay_v1` 1v/2v 分支拆解评测）
- **核心代码与上游源码**：
  - 上游只读仓库：`third_party/GraspGenX/`（[NVlabs/GraspGenX](https://github.com/NVlabs/GraspGenX)，固定提交 `16349a5c5d5cea1da6c3b0541d60c8312f0b0db6`，包版本 `1.0.0`，**Apache-2.0**，零修改）
  - 平台适配器：[graspgenx_adapter.py](../../../../mobile_manipulator/perception/graspgenx_adapter.py)、[grasp_interface.py](../../../../mobile_manipulator/perception/grasp_interface.py)（新增 `graspgenx_xarm_parallel` 约定）
  - 验证入口：[download_and_verify_graspgenx.py](../../../../launch/experiments/exp06_batch3/download_and_verify_graspgenx.py)、[run_task3b_graspgenx_replay.py](../../../../launch/experiments/exp06_batch3/run_task3b_graspgenx_replay.py)
- **原始数据与可视化**：
  - 官方参考验证：[task3b2_official_reference_verification.json](../../../../generated/experiments/exp06_batch3/graspgenx_official/task3b2_official_reference_verification.json) 与交互 3D HTML [graspgenx_official_sample_franka.html](../../../../generated/experiments/exp06_batch3/graspgenx_official/graspgenx_official_sample_franka.html)
  - 平台自定义夹爪回放：[task3b_graspgenx_replay_summary.json](../../../../generated/experiments/exp06_batch3/graspgenx/task3b_graspgenx_replay_summary.json) 与完整原始候选 `generated/experiments/exp06_batch3/graspgenx/graspgenx_moe_raw_proposals.json`
  - 自定义夹爪描述：`generated/weights/graspgenx/custom_grippers/xarm_parallel_frozen/{config.json,coll_mesh.obj,vis_mesh.obj}`

---

## 一、3B.1 官方实现、依赖、权重许可与运行条件核查

1. **项目与架构核实**：
   - 官方仓 [NVlabs/GraspGenX](https://github.com/NVlabs/GraspGenX)（`16349a5c`, Apache-2.0）包含 **条件扩散生成器**（DDPM 20 步，`r3_so3`, `ptv3vanilla` 骨干 + `sweep_volume_v2` 跨夹爪表征）与 **GraspMoE 混合采样器**（Diffusion 200 候选 + OBB 几何候选，由判别器统一打分排序）。
   - **关键架构核实**：官方 release 权重使用的是 **`ptv3vanilla`（原生 PyTorch SDPA 注意力）+ `sweep_volume_v2`（仅消费 12 维 `[extents_open, offset_open, extents_mid, offset_mid]` 扫掠体参数，不依赖 `tsdf.npy`）**。因此在笔记本 Turing 架构 **RTX 2060 6 GB (`sm_75`)** 上无需编译 FlashAttention2 / TensorRT / C++ 扩展即可使用官方 PyTorch 路径原生运行。
2. **权重与官方夹爪配置核验**：
   - 权重仓：HuggingFace `adithyamurali/GraspGenXModel`（commit `7c834043c11a11417e31d6d5ea9355801e40a2c1`，**NVIDIA Open Model License**）：
     - `release/gen/epoch_736.pth`（1,154.82 MB）：SHA256 `8b55f31cdb8340a573b4df27b027c15cff326bd6debcb389bf631d2aaab7ac44`
     - `release/dis/epoch_1056.pth`（461.47 MB）：SHA256 `cbf3f3bdb2e4c03fca8486ed24de0e6a8a859e6bd22bce2f1434a610335abd3e`
   - 官方夹爪配置集：HuggingFace `adithyamurali/gripper_descriptions`（commit `19a03c00d19aeaf052d0f6801f0041982d676e8a`，共 26 款官方夹爪，完整核验了 `franka_panda / arx_x5 / abb_yumi / fetch_robot / galaxea_g1` 等全部 `parallel_2f` 约定）。
3. **独立隔离环境**：新建 conda 环境 `env_graspgenx`（Python 3.11.18 + `torch==2.6.0+cu124` + `diffusers==0.43.0` + `trimesh==4.5.3` + `omegaconf==2.4.0` + `plotly==7.2.0`，editable 安装项目内 `third_party/GraspGenX`），与 `env_isaaclab / env_curobo / env_edgegrasp` 零交叉污染。

---

## 二、3B.2 官方参考示例与标准 Franka 夹爪验证

使用官方仓 `assets/sample_data/real_object_pc/` 的 3 组实采物体点云 + 官方 `franka_panda` 参数在 RTX 2060 上实测通过：

| 官方样本 | 点数 | 模式 | 生成候选 (`diff + obb`) | 得分范围 (中位 / 最大) | 高分 (`≥0.7`) 分布 (`diff / obb`) | 推理耗时 (ms) | 峰值显存 (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1740787815_545011` | `10,703` | `GraspMoE` (首帧热身) | `250` (`200 + 50`) | `0.431 / 0.897` | `75` (`67 / 8`) | `2,346.5` | `836.6` |
| `1740787815_545011` | `10,703` | `Diffusion Only` | `200` | `— / 0.815` | — | `366.6` | `819.3` |
| `1740787897_012511` | `4,050` | `GraspMoE` (热身稳态) | `250` (`200 + 50`) | `0.275 / 0.719` | `2` (`0 / 2`) | **`337.7`** | **`786.7`** |
| `1740788032_190651` | `3,526` | `GraspMoE` (热身稳态) | `250` (`200 + 50`) | `0.405 / 0.873` | `48` (`47 / 1`) | **`330.0`** | **`784.3`** |

- 模型冷加载耗时 `2.60 s`，静态显存 `545.3 MB`；稳态单帧推理仅 **`330–367 ms`**、峰值显存 **`< 0.84 GB`**，在 RTX 2060 6 GB 上资源裕度极大。同步已保存可交互 3D HTML [graspgenx_official_sample_franka.html](../../../../generated/experiments/exp06_batch3/graspgenx_official/graspgenx_official_sample_franka.html)。

---

## 三、3B.3 本平台冻结平行夹爪精确适配（`xarm_parallel_frozen`）

严格从平台冻结碰撞体单源 [parallel_gripper_usd_colliders.json](../../../../mobile_manipulator/assets/parallel_gripper_usd_colliders.json) 推导自定义夹爪描述（**绝不修改冻结夹爪或缩小任何碰撞体**）：

| 几何与坐标项 | 本平台冻结实测值 (`xarm_link6` 系) | GraspGen-X `xarm_parallel_frozen` 映射与核验 |
| :--- | :--- | :--- |
| **原点与坐标轴** | `z = 0` 在腕部法兰 `xarm_link6`；`+Z` 接近；`+Y` 闭合 | GraspGen-X 规范：`z = 0` 在腕部法兰、`+Z` 接近、**`+X` 闭合**（`GripperFrameAdapter` 显式绕 Z 轴对齐，零误差） |
| **掌前缘 / 指尖 / 有效夹深** | 掌前 `z = 103.15 mm`（含 D435 支架）；指尖 `z = 161.97 mm`；有效夹深 **`58.82 mm`** | `sweep_volume` Z 向长度 `0.05882 m`，中心 `offset = [0, 0, 0.13256]`（精准覆盖 `[103.15, 161.97] mm`），`fingertip_depth = 0.150 m` |
| **全开 / 半开内部扫掠腔** | 最大物理开口 `88.0 mm`（L1 安全夹宽上限 `80.0 mm`），单指厚 `31.93 mm × 32.00 mm × 66.93 mm` | `extents_open = [0.088, 0.032, 0.05882]`（全开内腔）、`extents_mid = [0.045, 0.032, 0.05882]`（半开内腔），`offset_open == offset_mid`（与官方 26 款 `parallel_2f` 严格一致） |
| **TCP 精确零误差回传** | `DEFAULT_TCP_OFFSET_Z_M = 142.0 mm` | 在 `graspgenx_xarm_parallel` 中锁定 `grasp_depth_m = tcp_offset_z_m = 0.142 m`，保证 `eef_pos_w = grasp_center_w - 0.142 * approach` **与 GraspGen-X 原生预测法兰位姿严格 0.000 mm 重合** |
| **外部厚指与 D435 掌部碰撞** | `sweep_volume` 仅编码内部夹持空腔，无法表达 `31.93 mm` 极厚指身与非对称 D435 支架（`+80.4 mm`） | **强制保留独立 Stage-2 15 轴 OBB 碰撞审计**（厚指进近早碰 + D435 掌部碰目标 + 闭合邻物扫掠），并纯在线测量夹腔内目标点云 Y 跨度给出真实 `predicted_width_m`（零 3D 真值） |

---

## 四、3B.4 `obs_replay_v1`（`C01–C10`, 1v / 2v）全量基准与分支拆解

严格遵守：纯在线高分辨率目标点云输入（无 3D 真值）、首轮不使用 RM4D 过滤/排序、不调分、不统一加插深、固定规划预算 `K=16`。

### 1. 双视角 (`2v`) 四模式分拆对照（固定预算 `K=16`）

| 用例 | 目标点数 | `MoE` 耗时 / 显存 | `MoE` (`250`) S2无碰 / 方向(`顶/斜/侧`) | `MoE` 规划 (`K=16`) | `Diff Only` (`200`) S2 / 规划 | `OBB Only` (`50`) S2 / 规划 | `DenseSide` (`1600–2100`) S2 / 规划 | Top-1 离线 `v2` / 深度 / 偏心 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C01_table_simple_box` | `34,868` | `4.31 s` / `1.01 GB` | `123` (`83/9/158`) | `0/16` (`16 L2_ik`) | `111` / `0/16` | `12` / `0/12` | `273` / `0/16` | — |
| `C02_shelf_simple_box` | `34,868` | `3.60 s` / `1.01 GB` | `123` (`83/9/158`) | `0/16` (`16 L2_ik`) | `111` / `0/16` | `12` / `0/12` | `273` / `0/16` | — |
| `C03_table_pudding_long_x` | `26,815` | `2.18 s` / `0.95 GB` | `131` (`92/14/144`) | **`2/16`** (`13 L2_ik`) | `119` / **`2/16`** | `12` / `0/12` | `313` / `0/16` | **`PASS`** (`diff, d=38.0mm, e=40.3mm`) |
| `C04_shelf_pudding_long_x` | `26,821` | `2.08 s` / `0.95 GB` | `133` (`92/14/144`) | **`1/16`** (`13 L2_ik`) | `121` / **`1/16`** | `12` / `0/12` | `315` / `0/16` | **`PASS`** (`diff, d=36.2mm, e=39.5mm`) |
| `C05_table_mug_handle_side` | `38,032` | `4.77 s` / `1.03 GB` | `71` (`82/18/150`) | `0/16` (`16 L2_ik`) | `71` / `0/16` | **`0`** / `0/0` | `227` / `0/16` | — |
| `C06_shelf_mug_handle_side` | `38,046` | `2.90 s` / `1.03 GB` | `69` (`83/22/145`) | `0/16` (`15 L2_ik`) | `69` / `0/16` | **`0`** / `0/0` | `225` / `0/16` | — |
| `C07_table_mug_handle_back` | `34,475` | `3.59 s` / `1.01 GB` | `66` (`85/24/141`) | **`2/16`** (`14 L2_ik`) | `66` / **`2/16`** | **`0`** / `0/0` | `200` / `1/16` | `FAIL` (`diff, d=26.5mm`) |
| `C08_shelf_mug_handle_back` | `34,472` | `2.65 s` / `1.01 GB` | `64` (`85/25/140`) | `0/16` (`16 L2_ik`) | `64` / `0/16` | **`0`** / `0/0` | `200` / `0/16` | — |
| `C09_shelf_pudding_sight_neighbor` | `15,627` | `0.99 s` / `0.87 GB` | `125` (`88/13/149`) | **`2/16`** (`10 L2_ik`) | `113` / **`2/16`** | `12` / `0/12` | `331` / **`1/16`** | **`PASS`** (`diff, d=27.2mm, e=47.8mm`) |
| `C10_shelf_pudding_corridor_neighbor` | `26,823` | `1.57 s` / `0.95 GB` | `62` (`92/14/144`) | `0/16` (`16 L2_ik`) | `62` / `0/16` | **`0`** / `0/0` | `142` / `0/16` | — |

*(注：单视角 `1v` 下 `MoE` 与 `Diff Only` 同样在 `C03/C04/C09` 直接于原生 Top-16 取得 `2–3/16` 规划通过且 Top-1 全部 `v2=PASS`，有效夹深 `25.1–25.4 mm`，其余 7 组 `16/16` 落于 `L2_ik`；单帧总耗时因点数减半降至 `1.04–2.48 s`，其中纯神经网络扩散前向始终稳定在 `~330–390 ms`，其余为 `38k` 原始点云上离群点去除与采样预处理。)*

### 2. 分支贡献与核心机理剖析

1. **几何候选（`OBB`） vs 扩散分支（`Diffusion`）的清晰角色分化**：
   - 在本平台的低平受限货架与非凸马克杯场景中，官方默认 `sparse OBB`（仅顶视 10 yaw × 5 Z）**贡献为 `0`**：对全部 4 个 `025_mug` 用例 Stage-2 通过数为 `0/50`（因 OBB 居中顶抓直接与中空杯体厚指干涉），对长盒虽有 `12/50` 通过碰撞却 `100%` 在固定前向站位 `L2_ik` 不可达；
   - **所有成功通过规划的抓姿（`C03/C04/C07/C09`）100% 来自纯扩散分支（`diff`）**，且其在长盒上自发学出了无掌触、深咬合（`d = 36.2–38.0 mm`）的高质量偏心抓姿。
2. **`dense-topandside` 为何在原生 Top-16 下反而退化（`3/10 → 1/10`）？**
   - 追加 `1,300–2,050` 个 OBB 顶/侧候选后，Stage-2 无碰候选暴涨至 `142–406` 个，但判别器对“物体后侧/正上方”等几何对称位置给出了更高评分（高达 `0.988`），在缺乏底盘站位可达性约束时直接将原本可行的扩散前/斜抓挤出了 Top-16！
3. **关键悬念：原生 Top-16 的 `0/16` 是“没生成好抓姿”还是“被无可达筛的 Top-16 截断掩埋”？**
   - 注意到 `MoE` 在全部 10 组场景（包括 `025_mug` 与 `C10` 窄通道）上均产出了 **`62–133`** 个通过冻结厚指严格碰撞审计的候选，且高达 **`140–158/250`** 个属于水平/低平侧抓方向！在原生 Top-16 中 `15–16/16` 死于 `L2_ik`（`base_ik_unreachable`）而非几何碰撞。任务 3E 的**全池无截断审计**直接验证了这批候选的真实全池覆盖率与真实 PhysX 可执行性（详见任务 3E 报告）。

---

## 五、复现命令

```bash
# 1. 官方参考示例与标准 Franka 验证（~20 s）
"$HOME/miniconda3/envs/env_graspgenx/bin/python" launch/experiments/exp06_batch3/download_and_verify_graspgenx.py

# 2. 自定义冻结平行夹爪在 obs_replay_v1 (C01-C10, 1v/2v) 全量基准
"$HOME/miniconda3/envs/env_graspgenx/bin/python" launch/experiments/exp06_batch3/run_task3b_graspgenx_replay.py --also-dense-side
```
