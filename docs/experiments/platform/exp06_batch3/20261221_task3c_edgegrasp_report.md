# 任务 3C 实验报告：第二种局部点云抓取方法选型与 `VN-EdgeGraspNet / EdgeGraspNet` 复现对照

- **日期**：2026-12-21
- **任务归属**：第三批任务 3C（在 Contact-GraspNet 与 EdgeGraspNet / VN-EdgeGraspNet 之间二选一并完成同回放集复现对照）
- **核心代码与上游源码**：
  - 上游只读仓库：`third_party/edge_grasp_network/`（[HaojHuang/Edge-Grasp-Network](https://github.com/HaojHuang/Edge-Grasp-Network)，固定提交 `4a38e4a08a00fc61bc4d51098eb0e01c4a28cd47`，**MIT License**，零源码修改）
  - 平台适配器：[edgegrasp_adapter.py](../../../../mobile_manipulator/perception/edgegrasp_adapter.py)、[grasp_interface.py](../../../../mobile_manipulator/perception/grasp_interface.py)（新增实测核验的 `edgegrasp_panda` 约定）
  - 基准入口：[run_task3c_edgegrasp_replay.py](../../../../launch/experiments/exp06_batch3/run_task3c_edgegrasp_replay.py)
- **原始数据**：
  - [task3c_edgegrasp_replay_summary.json](../../../../generated/experiments/exp06_batch3/edgegrasp/task3c_edgegrasp_replay_summary.json)
  - 原始全池候选落盘：`generated/experiments/exp06_batch3/edgegrasp/vn_edgegrasp_raw_proposals.json` 与 `edgegrasp_std_raw_proposals.json`

---

## 一、选型依据：为何选择 `EdgeGraspNet / VN-EdgeGraspNet` 而暂不复现 `Contact-GraspNet`

| 评估维度 | `HaojHuang/Edge-Grasp-Network` (ICRA 2023) | `Contact-GraspNet` (ICRA 2021) |
| :--- | :--- | :--- |
| **源码与官方权重可得性** | **作者官方 PyTorch 仓**，仓库直接附带 `vn_edge_grasp_net`（`ckpt-105`）与标准 `edge_grasp_net`（`ckpt-180`）预训练权重 | 官方仓为旧 TensorFlow 1/2，PyTorch 版多为社区第三方移植，权重需外链转换 |
| **开源许可** | 源码与权重统一 **MIT License** | NVIDIA Source Code License（非商用条款） |
| **环境与编译风险** | 纯 PyTorch + PyG 预编译 wheel（`torch_scatter / torch_cluster`），**零自编 CUDA C++ 算子**，隔离环境 `env_edgegrasp` 一次跑通 | 依赖老旧 `pointnet2_ops` CUDA 扩展与 Open3D/TF 链，易与 CUDA 12.4 / PyTorch 2.6 冲突 |
| **本课题研究价值** | 基于接触点对与局部边缘表征直接预测 SE(3) 局部抓姿（天然适合 `025_mug` 杯沿/杯壁等**非居中局部细薄结构**，且提供 `SE(3)` 旋转等变 VN 与非等变标准版内生对照） | 与 GraspGen-X 同属 NVIDIA 点云端到端范式，难以提供与 GraspGen-X 差异明显的局部接触边缘范式对照 |

因此本轮正式选定 **`HaojHuang/Edge-Grasp-Network`**，并同时复现其 **SE(3) 等变版 `vn_edgegrasp` (`ckpt-105`)** 与 **标准版 `edgegrasp_std` (`ckpt-180`)**。

---

## 二、运行环境、权重核验与夹爪坐标系精确标定

1. **隔离环境**：`env_edgegrasp`（Python 3.11 + `torch==2.6.0+cu124` + `torch_scatter-2.1.2` + `torch_cluster-1.6.3` + `torch_geometric==2.8.1`，与 `env_isaaclab / env_curobo / env_graspgenx` 完全隔离）。因 PyG 2.8 移除旧别名 `PointConv` 并默认路由 `radius/knn_graph` 至 `pyg-lib`，适配器仅在运行时内存注入 `PointConv=PointNetConv` 与 `torch_cluster.{radius,knn_graph}`，**对上游目录零改动**。
2. **权重校验（SHA256）**：
   - `vn_edgegrasp`（1.70M 参数，冷加载 `1.55 s`）：`local_emd_model-ckpt-105.pt` (`4666e76a...`)、`global_emd_model-ckpt-105.pt` (`b01d1396...`)、`classifier_model-ckpt-105.pt` (`b227c34e...`)、`std-ckpt-105.pt` (`4f19fe8f...`)；
   - `edgegrasp_std`（3.05M 参数，冷加载 `0.12 s`）：`local_emd_model-ckpt-180.pt` (`94f05bd6...`)、`global_emd_model-ckpt-180.pt` (`debfac75...`)、`classifier_model-ckpt-180.pt` (`7efd7f8b...`)。
3. **夹爪坐标轴与原点核验（读取上游 `hand.urdf` / `hand.obj` / `finger.obj` / `utility.py::orthognal_grasps` / `btsim.py`）**：
   - EdgeGraspNet 输出 `T_edge` 的原点位于 PyBullet `panda_hand` 质心（相对 URDF 法兰 `z_urdf = +40.0 mm`），`+Z` 为接近方向、`+Y` 为闭合方向；
   - 在 `T_edge` 局部系下：Panda 掌前缘 `z_edge = +25.96 mm`，目标接触中心 `des_pos` 位于 `z_edge = +65.0 mm`，指尖 `z_edge = +72.25 mm`；
   - 映射至本平台冻结平行夹爪（`xarm_link6` 掌前缘 `z = +103.15 mm`，默认 `TCP = 142.0 mm`，指尖 `z = +161.97 mm`）：设定 `edgegrasp_panda` 的 `origin_to_grasp_center_m = +0.055 m` 后，本平台掌前缘落在 `z_edge = +16.15 mm`（较 Panda 更保守安全 `9.8 mm`），指尖落在 `z_edge = +74.97 mm`（与 Panda 指尖偏差仅 `2.7 mm`），并保留完整独立厚指 `32.0 × 31.93 × 66.93 mm` + D435 掌部 15 轴 OBB 碰撞审计，不缩小碰撞体。
4. **合成 6×6×12 cm 标准盒参考验证**：
   - `vn_edgegrasp`：`1,500` 条有效边缘 → `100` 抓姿，最高分 `0.9839`（中位 `0.7786`），Top-1 映射抓心 `[1.0216, -0.0015, 0.6006]` 精确落于盒体上表面内部，推理 `536.5 ms`、峰值显存 **`2,280.4 MB`**；
   - `edgegrasp_std`：`1,500` 条边缘 → `100` 抓姿，最高分 `0.9694`（中位 `0.8115`），Top-1 映射抓心 `[1.0577, 0.0003, 0.6132]`，推理 `308.4 ms`、峰值显存仅 **`348.2 MB`**。

---

## 三、`obs_replay_v1`（`C01–C10`, 1v / 2v）全量基准结果

实验严格遵守：纯在线高分辨率目标/障碍点云输入（零 3D 真值）、零 RM4D 预筛/重排、按模型原生概率分降序取固定规划预算 `K=16`、冻结厚指碰撞审计与在线点云持物代理。

### 1. 双视角 (`2v`) 固定预算 `K=16` 对照表

| 用例 | `vn_edgegrasp` Stage-2 无碰 | `vn_edgegrasp` 规划通过 (`K=16`) | `vn_edgegrasp` Top-1 离线 `v2` / 深度 / 偏心 | `edgegrasp_std` Stage-2 无碰 | `edgegrasp_std` 规划通过 (`K=16`) | `edgegrasp_std` Top-1 离线 `v2` / 深度 / 偏心 | 推理耗时 (`vn / std`, ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C01_table_simple_box` | `110` | `3/16` (`12 L2_ik`) | **`PASS`** (`37.0 mm / 11.7 mm`) | `87` | `4/16` (`12 L2_ik`) | **`PASS`** (`37.0 mm / 11.7 mm`) | `294 / 303` |
| `C02_shelf_simple_box` | `110` | `2/16` (`12 L2_ik`) | **`PASS`** (`47.1 mm / 9.3 mm`) | `87` | `3/16` (`12 L2_ik`) | **`PASS`** (`47.1 mm / 9.3 mm`) | `319 / 292` |
| `C03_table_pudding_long_x` | `107` | `0/16` (`16 L2_ik`) | — | `113` | `0/16` (`16 L2_ik`) | — | `300 / 249` |
| `C04_shelf_pudding_long_x` | `106` | `2/16` (`13 L2_ik`) | **`PASS`** (`25.4 mm / 51.0 mm`) | `109` | `0/16` (`15 L2_ik`) | — | `283 / 238` |
| `C05_table_mug_handle_side` | `103` | `1/16` (`15 L2_ik`) | **`PASS`** (`18.4 mm / 41.4 mm`) | `116` | `1/16` (`15 L2_ik`) | **`PASS`** (`18.4 mm / 41.4 mm`) | `356 / 285` |
| `C06_shelf_mug_handle_side` | `91` | `1/16` (`15 L2_ik`) | `FAIL` (`27.6 mm / 47.4 mm`) | `98` | `2/16` (`14 L2_ik`) | **`PASS`** (`28.0 mm / 49.7 mm`) | `450 / 281` |
| `C07_table_mug_handle_back` | `103` | `0/16` (`16 L2_ik`) | — | `108` | `1/16` (`15 L2_ik`) | `FAIL` (`28.8 mm / 50.1 mm`) | `438 / 293` |
| `C08_shelf_mug_handle_back` | `97` | `1/16` (`15 L2_ik`) | **`PASS`** (`26.5 mm / 51.6 mm`) | `112` | `1/16` (`15 L2_ik`) | **`PASS`** (`29.4 mm / 50.9 mm`) | `441 / 319` |
| `C09_shelf_pudding_sight_neighbor` | `96` | `0/16` (`12 L2_ik, 4 L3`) | — | `102` | `0/16` (`16 L2_ik`) | — | `464 / 369` |
| `C10_shelf_pudding_corridor_neighbor` | `28` | `0/16` (`16 L2_ik`) | — | `33` | `0/16` (`16 L2_ik`) | — | `534 / 384` |
| **合计 (`2v`, `K=16`)** | 均值 `95.1` | **`6/10` 有规划解** | **`5/10` Top-1 `v2=PASS`** | 均值 `96.5` | **`6/10` 有规划解** | **`5/10` Top-1 `v2=PASS`** | `388 / 296` (中位) |

### 2. 单视角 (`1v`) 固定预算 `K=16` 摘要

- **`vn_edgegrasp` (`1v`)**：Stage-2 无碰均值 `84.7`（每场景 150 原始候选），在 `K=16` 原生排序下有 `3/10` 用例通过规划，其中 **`2/10` Top-1 `v2=PASS`**（**`C07` 桌面朝背马克杯** `d=26.0 mm` 与 **`C09` 视线邻物长盒** `d=30.5 mm`），推理中位 `253 ms`、峰值显存 `1,208–1,533 MB`。
- **`edgegrasp_std` (`1v`)**：Stage-2 无碰均值 `91.0`，`K=16` 原生排序下 `4/10` 有规划解，其中 **`3/10` Top-1 `v2=PASS`**（`C01/C02` 轻盒 `d=47.5 mm` 与 **`C05` 桌面马克杯** `d=15.2 mm`），推理中位 `252 ms`、峰值显存仅 `194–240 MB`。

---

## 四、核心发现与能力边界

1. **首次纯在线攻克异形非凸 `025_mug`**：与解析 A/C（`0/4`）及 VGN（原仓与前向锥均 `0/4`）形成鲜明反差，基于接触边表征的 `EdgeGraspNet` 在**零 3D 真值、零 RM4D 预筛、严守冻结厚指碰撞**条件下，`edgegrasp_std (2v)` 在 **`3/4` 马克杯工况（`C05/C06/C08`）** 直接于原生 Top-16 产出通过完整规划与 `offline_v2=PASS` 的局部杯沿/杯壁深咬合抓姿（`d = 18.4–29.4 mm`），`vn_edgegrasp (2v)` 亦直接攻克 `C05/C08`（且 `1v` 攻克 `C07`）。
2. **咬合深度与几何质量显著优于 VGN**：在普通盒 `C02` 上，EdgeGraspNet 的有效夹持深度达 **`47.14 mm`**、水平偏心仅 **`9.32 mm`**（对比第二批 VGN 的偏浅高偏心失败案例 `ecc = 42.8–65.6 mm`）。
3. **主要瓶颈仍为“无机器人可达性先验导致的 Top-16 `L2_ik` 截断”**：无论 `vn_edgegrasp` 还是 `edgegrasp_std`，每场景均有 **`87–116`** 个（`C10` 亦有 `28–33` 个）通过严格冻结厚指与邻物碰撞审计的候选，但在原生概率分 Top-16 内，**`12–16 / 16` 个均因来自背面/陡顶而被固定站位 `L2_ik` 拒绝**。这一现象与任务 3B 的 GraspGen-X 高度一致，说明当前缺失的关键环节并非候选几何覆盖不足，而是**面向特定底盘站位 `(x,y,yaw)` 的可达性排序/联合筛选**（详见任务 3E 全池覆盖分析与真实 PhysX 验收）。
4. **`VN-EdgeGraspNet` vs `EdgeGraspNet-std` 资源与表现权衡**：`edgegrasp_std` 显存仅 `0.20–0.35 GB`（较 SE(3) 等变 VN 版 `1.2–2.28 GB` 低 `~6×`）、推理更快（`296 vs 388 ms`），且在水平固定重力朝向的货架/桌面场景下 `Top-16` 覆盖率不弱于甚至略优于 VN 版（原因：重力方向先验在桌面/货架中本身是有益信息，完全 SO(3) 等变反而削弱了对重力方向的敏感度，但 VN 版在任意旋转位姿下泛化潜力更强）。

---

## 五、复现命令

```bash
"$HOME/miniconda3/envs/env_edgegrasp/bin/python" launch/experiments/exp06_batch3/run_task3c_edgegrasp_replay.py --also-std
```
