# 任务 3A 实验报告：统一局部环境建模、多底盘视角融合一致性与分辨率几何损失分析

- **日期**：2026-12-21
- **任务归属**：第三批任务 3A（3A.1 架构复核 / 3A.2 统一局部环境模型 / 3A.3 五类多视角多底盘融合验证 / 3A.4 点云与体素/TSDF 分辨率几何损失分析）
- **核心代码**：
  - [unified_local_env.py](../../../../mobile_manipulator/perception/unified_local_env.py)
  - [test_unified_local_env_and_candidate_store.py](../../../../tests/perception/test_unified_local_env_and_candidate_store.py)
  - [capture_multibase_replay_isaac.py](../../../../launch/experiments/exp06_batch3/capture_multibase_replay_isaac.py)
  - [verify_task3a_local_env_and_resolution.py](../../../../launch/experiments/exp06_batch3/verify_task3a_local_env_and_resolution.py)
- **原始数据**：
  - [task3a_local_env_and_resolution_summary.json](../../../../generated/experiments/exp06_batch3/task3a/task3a_local_env_and_resolution_summary.json)
  - 多底盘实采回放集：`generated/experiments/exp06_batch3/multibase_replay_v1/`（`C06_shelf_mug_handle_side_multibase` 与 `C10_shelf_pudding_corridor_neighbor_multibase`）

---

## 一、3A.1 现有环境建模架构复核

对既有核心模块 [multiview_fusion.py](../../../../mobile_manipulator/perception/multiview_fusion.py)、[observation_replay.py](../../../../mobile_manipulator/perception/observation_replay.py)、[vgn_grasp_generator.py](../../../../mobile_manipulator/perception/vgn_grasp_generator.py)、[grasp_interface.py](../../../../mobile_manipulator/perception/grasp_interface.py)、[curobo_grasp_planner.py](../../../../mobile_manipulator/planning/curobo_grasp_planner.py) 及碰撞代理链路的逐项审查结果如下：

| 模块 | 已有能力 | 重复计算与瓶颈 | 坐标系与语义风险 | 缺失接口 |
| :--- | :--- | :--- | :--- | :--- |
| `multiview_fusion.py` | 多视角点云融合、3D 自由空间雕刻（Ray-Marching）、6 通道 2.5D BEV、聚类构建在线 `UsdCollisionValidator` | 每次更新即对目标与障碍点云执行固定体素降采样（`4 mm` / `6 mm`）并截断上限（`2,400` 点），**永久丢弃原始高分辨率几何** | `LocalOccupancyGrid3D` 合并静态结构与动态障碍或依赖外部静态盒补注；`task_frame` 与 `world` 需调用方自行转换 | 无原始 RGB-D 完整帧历史与逐帧底盘位姿 `(x,y,yaw)` 记录；无五态分离占据；无按需 TSDF / cuRobo 导出 |
| `observation_replay.py` | 严格分离在线回放与离线真值，支持零 Isaac 重放 | 仅支持 `obs_replay_v1` 格式；每次调用重新走 `MultiViewSceneFusion` 并按固定降采样输出 | `base_pose_w` 曾默认取用例级单值，多底盘移动后逐帧底盘轨迹未保留到统一视图 | 缺少对历史 `m2c_obs_cache` 及移动底盘多帧数据的统一入口 |
| `vgn_grasp_generator.py` | 40³ 窄带 NumPy TSDF 积分器（与 Open3D 对齐）与目标关联 | 直接从原始 `views` 重跑反投影建 TSDF，与 `MultiViewSceneFusion` 的自由空间雕刻重复计算深度光线 | TSDF 框锚定在世界轴对齐盒（`floor_z - 0.05`），与 `LocalOccupancyGrid3D`（任务系）锚点不同 | 未与统一环境对象共享深度帧源与分辨率配置 |
| `grasp_interface.py` | 统一 `GraspObservationInput`、`GripperFrameAdapter` 与四阶段评测 | 仅透传融合后的降采样点云，下游点云抓取网络（GraspGen-X / EdgeGraspNet）被迫消费已低分辨率截断的点云 | 外部方法 `frame_id` 转换依赖 `task_frame` 与 `T_world_camera_latest` 一致性 | 缺少按需指定不同抓取器目标点云分辨率的构建接口 |
| `curobo_grasp_planner.py` | 将静态结构与在线聚类障碍转换为 cuRobo `WorldConfig` 立方体 | 直接从 `validator` 私有静态/动态盒表读取转换，耦合在规划器内部 | 动态障碍盒与目标点云代理需确保排除目标本身 | 缺少环境层直接导出 `WorldConfig` 立方体字典的标准接口 |

**核心架构结论**：必须以“单一观测源 + 多分辨率按需视图”避免大规模重写，同时**绝不能把所有抓取输入强制量化到同一张 7.5–10 mm 粗体素网格**。

---

## 二、3A.2 统一局部环境模型设计（`UnifiedLocalEnvironment`）

在保留原有 `MultiViewSceneFusion` 与 `LocalOccupancyGrid3D` 向后兼容的前提下，新增 [unified_local_env.py](../../../../mobile_manipulator/perception/unified_local_env.py)：

1. **原始观测与轨迹完整留存**：`ViewObservationRecord` 逐帧保存原始 `rgb`、`depth_m`、`valid_depth`、`K`、`T_world_optical`、`target_mask`、`obstacle_mask`、`q_view_actual` 以及该帧采集时刻的真实底盘世界位姿 `base_pose_w=(x,y,yaw)`。
2. **高分辨率点云零损保留 + 按需降采样**：每帧反投影后的原始高分辨率目标点云与非目标障碍点云原样存储于统一世界/任务双视图中，`get_target_points(frame, resolution_m)` / `get_obstacle_points(...)` / `get_scene_points(...)` 支持 `resolution_m=None`（零损原始几何，供 GraspGen-X 与 EdgeGraspNet 消费）或按需任意体素降采样。
3. **五态分离 3D 局部占据栅格（`SeparatedLocalOccupancyGrid3D`）**：在继承 `LocalOccupancyGrid3D`（兼容旧 4 态接口）的基础上显式分离：
   - `0 = VOXEL_UNKNOWN`（未知空间，严禁视为空闲）；
   - `1 = VOXEL_FREE`（经光线雕刻确认的已知自由空间）；
   - `2 = VOXEL_OCC_TARGET`（目标物体占据）；
   - `3 = VOXEL_OCC_OBSTACLE`（非目标动态障碍占据）；
   - `4 = VOXEL_OCC_STATIC`（已知桌面/货架固定结构占据，独立光栅化注入，不被自由空间误雕刻）。
4. **统一下游导出接口**：
   - `build_tsdf(size_m=0.30, resolution=40)`：按需复用同一组 `ViewObservationRecord` 生成窄带 TSDF（不预常驻计算）；
   - `build_online_validator(carve_free_space=True)`：导出平台统一 `UsdCollisionValidator`；
   - `export_curobo_cuboids()`：直接输出静态结构 + 动态障碍的 cuRobo 立方体字典；
   - `build_grasp_observation(...)`：按需为不同抓取生成器提供高分辨率或指定分辨率的 `GraspObservationInput`。
5. **单元测试**：[test_unified_local_env_and_candidate_store.py](../../../../tests/perception/test_unified_local_env_and_candidate_store.py) 全部通过（覆盖五态分离、高分辨率保真、TSDF 按需生成、cuRobo 导出、多视角一致性计算及与任务 3D 候选库的无损序列化往返）。

---

## 三、3A.3 多视角与多底盘融合坐标一致性验证

覆盖任务单要求的全部 5 类工况：① 固定底盘不同腕部视角（`obs_replay_v1` 全 10 组双视角 + `m2c_obs_cache` 3 视角）；② 纯底盘平移（`Δy = +140 mm`）；③ 纯底盘偏航旋转（`Δyaw = -16.1°`）；④ 平移与偏航同时发生（`Δx=+50 mm, Δy=-120 mm, Δyaw=+14.0°`）；⑤ 目标局部遮挡与邻物干扰（`C09/C10` 及 `C10_multibase`、`S2b` 3 视角重遮挡罐头）。

其中②–④通过独立单实例最小采集脚本 [capture_multibase_replay_isaac.py](../../../../launch/experiments/exp06_batch3/capture_multibase_replay_isaac.py) 在真实 Isaac Sim 4.5（`exp04_rack35_mixed`）下采集 8 帧带真实底盘位姿与邻物的 RGB-D 观测（总耗时 32.3 s），随后全量在纯 CPU 上由 `evaluate_multiview_consistency()` 量化验证：

| 验证工况 | 场景与视角子集 | 底盘最大平移 / 偏航差 | 融合原始目标点数 | 重叠区配准中位误差 (mm) | 重叠区 P90 误差 (mm) | 离线真值表面中位 / P95 误差 (mm) | 落入自由体素重影比 | 未知空间演化 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ① 固定底盘双腕部视角 | `C01–C10` 固定底盘 (`obs_replay_v1`, 10 组) | `0.31 mm / 0.07°` | `15,627–38,046` | **`0.466–0.553`** | `5.8–8.2` | `1.30–2.32 / 2.75–3.48` | **`0.0000`** | `0.61→0.41` (C02) |
| ①+⑤ 固定底盘 3 视角重遮挡 | `S2b_heavy_occ_can_wide` (3 视含双邻物) | `0.00 mm / 0.00°` | `33,713` (+149k 障) | **`0.384–0.777`** | `0.98–13.8` | — | **`0.0000`** | `0.51→0.39→0.36` |
| ② 纯底盘平移 (`+140 mm`) | `C06_mug_multibase` (`v0 + v1`) | `140.14 mm / 0.10°` | `51,526` | **`0.261`** | `0.508` | `1.575 / 3.156` | **`0.0000`** | `0.598→0.519` |
| ③ 纯底盘偏航 (`-16.1°`) | `C06_mug_multibase` (`v0 + v2`) | `0.20 mm / 16.06°` | `51,997` | **`0.249`** | `0.409` | `1.575 / 3.123` | **`0.0000`** | `0.598→0.586` |
| ④ 平移 + 偏航同时发生 | `C06_mug_multibase` (`v0 + v3`) | `129.98 mm / 14.05°` | `51,523` | **`0.264`** | `5.003` | `1.554 / 3.059` | **`0.0000`** | `0.598→0.587` |
| ②–④ 全 4 视角融合 (异形杯) | `C06_mug_multibase` (`v0+v1+v2+v3`) | `140.14 mm / 16.06°` | `103,084` | **`0.249–0.281`** | `0.41–6.03` | `1.565 / 3.116` | `0.0969` * | `0.598→0.519→0.509→0.506` |
| ②+⑤ 平移 + 窄通道邻物 | `C10_pudding_multibase` (`v0 + v1`) | `140.12 mm / 0.09°` | `29,769` (+46k 障) | **`0.260`** | `1.485` | `1.309 / 2.757` | **`0.0000`** | `0.656→0.580` |
| ③+⑤ 偏航 + 窄通道邻物 | `C10_pudding_multibase` (`v0 + v2`) | `0.11 mm / 16.07°` | `27,337` | **`0.247`** | `0.755` | `1.303 / 2.753` | **`0.0000`** | `0.656→0.644` |
| ④+⑤ 平移+偏航 + 邻物 | `C10_pudding_multibase` (`v0 + v3`) | `129.98 mm / 14.06°` | `27,538` | **`0.254`** | `8.909` | `1.312 / 2.766` | **`0.0000`** | `0.656→0.642` |
| ②–⑤ 全 4 视角融合 (邻物) | `C10_pudding_multibase` (`v0+v1+v2+v3`) | `140.12 mm / 16.07°` | `57,202` | **`0.247–0.284`** | `0.76–10.17` | `1.311 / 2.753` | `0.0355` * | `0.656→0.580→0.569→0.561` |

> **关键实测发现（坐标一致性与体素雕刻边界效应）**：
> 1. **亚毫米级外参/位姿融合精度**：无论纯平移（`+140 mm`）、纯偏航（`-16.1°`）还是平移+偏航同时变化，在统一世界系下跨帧点云重叠区配准中位误差稳定在 **`0.247–0.284 mm`**，与离线真实网格的表面误差中位 **`1.30–1.58 mm`**、P95 **`2.75–3.16 mm`**，完全无系统性平移/旋转错位或重影；
> 2. **4 视角下 `ghost_target_in_free_voxel_ratio` 升至 `3.55%`（C10）与 `9.69%`（C06）的真实机理**：并非点云错位（重叠误差仍为 `0.26 mm`），而是 **`10 mm` 离散体素对 `5.96 mm` 薄壁中空杯沿的次体素掠射效应**——当新增视角从不同仰角穿过中空杯腔内部或贴近棱边时，自由空间射线穿过与杯壁/盒棱共享的同一个 10 mm 体素并将其改写为自由。这直接从底层证明：**绝不能将 10 mm 占据栅格替代高分辨率原始点云用于细薄几何抓姿生成！**

---

## 四、3A.4 地图分辨率与局部几何信息损失分析

### 1. 点云降采样分辨率对代表性局部结构的影响

在 4 类典型代表物体上扫描 `raw / 1.0 / 2.0 / 4.0 / 5.0 / 7.5 / 10.0 mm` 体素降采样：

| 分辨率 | `C06 025_mug` 总点数 / 内存 / 孔洞 P95 | `C06` 杯沿点数 / 弧覆盖 / 把手点数 | `C04/C10` 长盒总点数 / 棱边点数 / Y/Z 收缩 (mm) | `C10` 邻物通道最小 3D 间隙 (mm，真值不可过 32mm 指) | `S2b` 圆柱罐头点数 / 邻物间隙 (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`raw`** | `38,046` / `891.7 KB` / `0.00 mm` | `11,959` / `360°` / `2,710` | `26,823` / `5,513` / `1.84 / 1.74` | **`27.12`** (`min_y=27.02`) | `33,713` / `108.28` |
| **`1.0 mm`** | `15,689` / `367.7 KB` / `0.54 mm` | `4,920` / `360°` / `1,225` | `13,375` / `2,496` / `1.84 / 1.85` | `27.12` (`min_y=26.99`) | `13,249` / `108.34` |
| **`2.0 mm`** | `4,967` / `116.4 KB` / `1.12 mm` | `1,549` / `360°` / `437` | `4,213` / `776` / `1.87 / 1.93` | `27.45` (`+0.33`) | `4,009` / `108.52` |
| **`4.0 mm`** | `1,435` / `33.6 KB` / `2.23 mm` | `460` / `360°` / `123` | `1,114` / `272` / `1.89 / 2.68` | `28.80` (`+1.68`) | `1,149` / `108.64` |
| **`5.0 mm`** | `974` / `22.8 KB` / `2.75 mm` | `350` / `360°` / `89` | `718` / `140` / `2.90 / 2.59` | `27.19` | `719` / `110.15` |
| **`7.5 mm`** | `423` / `9.9 KB` / `4.14 mm` | `119` / `360°` / `46` | `344` / `85` / `2.13 / 2.02` | `27.23` | `356` / `109.38` |
| **`10.0 mm`** | `282` / `6.6 KB` / `5.41 mm` | **`92` / `340°` (破缺!) / `34`** | `173` / **`42`** / **`3.98 / 5.80`** | **`30.32` (`+3.20 mm` 假放宽!)** | `199` / `111.15` (`+2.87`) |

### 2. 局部 3D 占据栅格与窄带 TSDF 分辨率代价扫描

| 体素步长 | 占据网格尺寸 (`C02 / C06`) | 占据构建耗时 (ms) | 占据内存 | 目标体素数 (`C02 / C06`) | 30 cm TSDF 分辨率 | TSDF 积分耗时 (ms) | TSDF 内存 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10.0 mm` | `50³` (`50 cm`) | `117–126` | `2.44 MB` | `223 / 343` | `30³` | `28–29` | `211 KB` |
| `7.5 mm` | `67³` (`50 cm`) | `160` | `5.87 MB` | `651 / —` | `40³` (VGN 官方) | `29` | `500 KB` |
| `5.0 mm` | `100³` (`50 cm`) | `288` | `19.53 MB` | `2,091 / —` | `60³` | `44` | `1.69 MB` |
| `2.5 mm` | `120³` (`30 cm`) | `480` | `33.75 MB` | `12,520 / —` | `120³` | `236` | `13.50 MB` |

### 3. 对下游抓取生成器与碰撞检查的选型依据

1. **点云抓取生成器输入（GraspGen-X / EdgeGraspNet）**：必须输入**`raw` 或 `≤ 2.0 mm`** 保留的高分辨率目标点云（内存仅 `116–892 KB`、零损保留 `1,549–11,959` 杯沿点与 `437–2,710` 把手点），由各模型在内部按其训练分布重采样（GraspGen-X 3,500 点、EdgeGraspNet `4.5 mm`）；
2. **狭窄夹指通道与厚指碰撞审计**：当体素退化至 `10.0 mm` 时，`C10` 邻物间隙出现 **`+3.20 mm`** 虚增、盒体 Z 向收缩 `5.80 mm`、杯沿弧线破缺 `20°`，因此在线碰撞审计必须继续直接基于高分辨率非目标点云与真实 15 轴 OBB，不可简化为 `10 mm` 体素查询；
3. **3D 自由/未知空间与 TSDF**：局部未知空间统计保留 `10.0 mm`（`2.44 MB`, `~120 ms`）已足够用于视点信息增益与夹腔未知度诊断，无需引入 `2.5 mm`（`33.8 MB`）或大型 ESDF/nvblox 框架；TSDF 按需在 `VGN` 调用时才构建。

---

## 五、复现命令

```bash
# 1. 纯 CPU 单元测试（任务 3A + 3D.1）
python3 tests/test_unified_local_env_and_candidate_store.py

# 2. 单实例 Isaac Sim 多底盘观测补采（32.3 s）
"$HOME/miniconda3/envs/env_isaaclab/bin/python" launch/experiments/exp06_batch3/capture_multibase_replay_isaac.py \
    --headless --enable_cameras --device cpu --render-gpu 0 --rendering_mode performance

# 3. 纯 CPU 多视角/多底盘一致性 + 点云/体素/TSDF 分辨率损失全套验证（15 s）
python3 launch/experiments/exp06_batch3/verify_task3a_local_env_and_resolution.py
```
