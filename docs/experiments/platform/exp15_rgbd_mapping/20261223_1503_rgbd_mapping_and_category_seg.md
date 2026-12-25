# exp15 类别驱动实例分割、双后端三维 ESDF 建图与 cuRobo V2 规划接入验证

2026-12-23 · platform · exp15_rgbd_mapping · Q2 · Q3 · Q12 · 待复核

## 结论与边界

本轮离线平台验证在单卡 RTX 2060 (6 GB) 上完成了 **15A（YOLOE / YOLO26-seg 官方预训练实例分割）**、**15B（本地 cuRobo V2 原生 Mapper 与 NVIDIA `nvblox_torch 0.0.10` 双后端三维 ESDF 建图及同规划器三层接入核验）** 与 **15C（真实 15A 预测掩膜到三维建图与规划端联通）**，并同步修复了 exp13/exp14 遗留的 cuRobo 场景缓存旋转遗漏缺陷。核心结论如下：

1. **15A 官方预训练分割能力与微调判定**：
   - 在 37 帧离线开发诊断帧（`obs_replay_v1` 20 帧与 `m2b1_obs_cache_17` 17 帧分开统计，均非独立测试集）上，**A1 YOLOE (`yoloe-26s-seg.pt`)** 全集检出率为严格模式 **5/37 (13.5%)**、预声明宽类模式（`cup -> mug`）**12/37 (32.4%)**；**A2 YOLO26-seg (`yolo26s-seg.pt`)** 因 COCO 80 词表缺失 `box` / `can` / 严格 `mug`，严格模式检出 **0/37**（30 帧标 `unsupported_category`），宽类模式检出 **3/37 (8.1%)**（22 帧 `unsupported_category`）。
   - **已检出帧的掩膜与 3D 几何质量极高**：A1 YOLOE 在全部 12 帧检出样本上平均掩膜 IoU 达 **0.9618**（邻物误叠率 **0.000**），反投影 3D 目标点云相对受控掩膜的中心偏差仅 **0.08–0.84 mm**、拟合宽度偏差仅 **-0.25 至 +0.45 mm**；93 次独立核实的负对照缺席查询误检率为 **0/93 (0.0%)**；单帧推理耗时 **15.65 ms**（峰值显存 **191.75 MB**）。
   - **按类微调结论**：`mug` (`ycb_025_mug`) 失败主因是提示词对齐（YOLOE 稳定预测为 `cup`），宽类对齐后已达 **7/8 (87.5%) 帧召回、4/4 场景召回**（均 IoU 0.9441），短期无需专门微调；而 `box`（3/19，含端面狭长且带路径追踪噪点的 `ycb_008_pudding_box` 0/8 与纯色盒 3/11）、`can`（0/3）与纯色无纹理 `bottle`（2/7，仅侧斜视恢复）受纯色几何体/仿真噪点域差主导，**后续需要针对仿真与 YCB 资产微调**。现有 `m2b3_synth_dataset`（180 帧）缺 `mug`、无真实 `instance_id` 且全为纯色几何体，**不能直接单独用于 4 类实例分割微调**。
2. **15B 双后端三维 ESDF 建图与 xArm6 cuRobo V2 混合规划接入**：
   - 在统一 10 mm 输出 ESDF 契约（`UniformESDFGrid`，`(nx, ny, nz)` `xyz` 轴序、单位 `m`、内负外正、显式 `observed_mask`）下，**B1（本地 `third_party/curobo@78fd485` 原生 Mapper，5 mm TSDF -> 10 mm ESDF）** 与 **B2（隔离环境 `env_nvblox` 中 `nvblox_torch 0.0.10`，10 mm TSDF/ESDF）** 均在 RTX 2060 上实测跑通。
   - **解析基准**：已知盒体上 B2 精度与速度更优（符号准确率 **98.35%** vs B1 **92.94%**，近表面 3 cm MAE **5.69 mm** vs **8.00 mm**，缓存态 ESDF 计算+查询 **~5 ms** vs **~235 ms**）；20 mm 薄板上 B1 因 5 mm 细 TSDF 内部召回更高（**80.21%** vs B2 **50.00%**），且 B1 在 `env_curobo` 内零跨环境序列化开销（B1 峰值显存 71.4 MB，B2 初始化实际 GPU 显存增量 364.0 MB）。
   - **同规划器三层验证全部通过**：同一套 xArm6（舒适限位 + 冻结平行夹爪 + D435 支架）cuRobo V2 `VoxelGrid + Cuboid` 规划器分别接入 B1 与 B2 后：
     - **第 2 层（活体碰撞核查询）**：2A 障碍移入/移出自动刷新在 B1（穿透 `0.0 -> 0.0322 m -> 0.0`）与 B2（`0.0 -> 0.0346 m -> 0.0`）上均通过（两后端仅差 2.4 mm）；2B 原地 90° 旋转显式复现了旧签名漏更新漏洞（`reloaded=False`、探针 6 漏报碰撞），修复后含规范化四元数签名自动刷新（`reloaded=True`、穿透 `0.0439 m`，与 `force=True` 逐位一致）；2C 多站位 `b0..b3` 同步刚体变换下，B1 与 B2 在 C06/C10 全部 96 次探针判定上 **100% (96/96) 一致**，开启 `unknown_as_occupied=True` 后碰撞探针从 `4–5` 增至 `11/12`，证实未知区策略直达规划核。
     - **第 3 层（完整轨迹规划）**：C06 与 C10 上 `Cuboid`、`B1+Cuboid`、`B2+Cuboid` 均在 **1.23–1.28 s** 内规划出 61 步逐点无碰轨迹（总峰值显存 **175.96 MB**）；向目标位姿移入 B1 盒体 ESDF 后规划状态由 `clear_succ=True` 立即转为 `blocked_succ=False`。
   - **发现并规避上游隐蔽缺陷**：定位到 `third_party/curobo` `data_voxel.py` 在 `float32(60 * float32(0.01)) / float32(0.01) = 59.999996` 处经 `wp.int32` 下舍入截断为 `59` 导致三维步长错位；已在 `UniformESDFGrid.to_curobo_voxel_grid()` 中通过逐轴 `nextafter`（~10⁻⁷ m）无侵入规避（未改动 `third_party/curobo`），修复后 CPU 三线性穿透（`0.032187 m`）与 GPU Warp 碰撞核输出（`0.032199 m`）误差缩至 **0.012 mm**。
3. **15C 真实预测联通**：
   - 全程使用 15A 实际网络保存的预测掩膜（零真值掩膜回退），在检出（C06 `mug`）、带近距未识别邻物检出（`occ_bottle` + 未识别 `can` 邻物）、YOLOE 漏检（C01 `box`）与 YOLO26 不支持（C10 `box` + `can` 邻物）4 类场景上完成端到端联通：
     - 目标检出时仅从预测掩膜提取 3D 点云（24,473 / 21,372 点）并从环境 ESDF 排除预测目标，同时未识别 `can` 邻物在环境 ESDF 中保持中位距离 **0.00 mm**（99.96% 点 <=20 mm）；
     - 目标漏检或类别不支持时，提取目标点云为 0，下游提交闸门显式拦截（`eligible_for_submission=False`），同时未识别目标与邻物障碍在环境 ESDF 中保持中位距离 **0.00–0.19 mm**、未知空间比例完整保留（**84.8%–96.7%**），且规划器活体防碰检查持续生效。

**验证边界（不得外推）**：
- 本轮全部为离线已有数据验证，**未启动 Isaac Sim，未执行物理抓取，未开展模型训练，未连接实机或真机标定**；
- 37 帧分割评测集为既有开发诊断集，不代表独立测试集泛化率，也未开启封存 `H1–H4`；
- `multibase_replay_v1` 历史帧未存储独立机器人本体掩膜，15B 实景建图已显式标注 `robot_body_mask_applied=False`，在线上机部署时仍需接入机械臂自遮挡过滤。

## 问题、对照与判据

| 子实验 | 对应研究问题 | 对照对象 | 关键判据 |
|---|---|---|---|
| **15A** | Q2（按类别目标识别可行性与边界） | A1 YOLOE (`yoloe-26s-seg.pt`) vs A2 YOLO26-seg (`yolo26s-seg.pt`)；严格匹配 vs 预声明宽类 (`cup->mug`)；预测掩膜 3D 点云 vs 受控参考掩膜 | 仅输入 RGB + `target_class` 零真值泄漏；明确区分 5 类状态码；分集/分类/全集与共同支持集对比；仅在独立核实无查询类帧上测负对照误检；给出明确按类微调结论 |
| **15B** | Q3、Q12（双后端三维 ESDF 建图与 cuRobo V2 规划接入） | B1 cuRobo V2 原生 Mapper vs B2 `nvblox_torch 0.0.10` vs 既有 Cuboid 基线 | 统一 `(nx,ny,nz)` / `m` / 内负外正契约；先经解析盒体与薄板精确 SDF 校验再跑 C06/C10 四站位实景；严格分层验证（第 1 层 ESDF 生成、第 2 层同规划器活体碰撞查询响应移入/移出/原地旋转/换站位/未知策略、第 3 层完整轨迹规划） |
| **15C** | Q2、Q3（真实识别与建图联通及安全保底） | 15A 真实预测掩膜（检出 / 带邻物检出 / 漏检 / 不支持）接入 15B ESDF + `UnifiedLocalEnvironment` + 规划器 | 零真值掩膜回退；目标漏检/不支持时未识别目标、邻物障碍与未知空间仍完整保留，且下游拦截无目标抓取提交 |

## 配置、版本、数据划分与预算

### 1. 主机与隔离环境版本（核实既有 `env_curobo` 未被污染）

- **主机 GPU**：NVIDIA GeForce RTX 2060（6144 MiB 总显存，Driver 580.196.07，Ubuntu 22.04.5 LTS），所有 GPU 任务严格串行执行。
- **既有规划环境 `env_curobo`**（未修改）：Python 3.10.22，PyTorch `2.7.0+cu128`，NumPy `2.2.6`，Warp `1.18.0`，本地 `third_party/curobo`（commit `78fd485`，version `0.8.0.post1.dev43`）；`ultralytics=False`，`nvblox_torch=False`。
- **新建隔离环境 `env_vision_seg`**（专供 15A）：Python 3.10.22，PyTorch `2.7.0+cu128`，`ultralytics==8.4.254` + 官方 `ultralytics/CLIP`（commit `90b7aac`），`nvblox_torch=False`。
- **新建隔离环境 `env_nvblox`**（专供 15B-2）：Python 3.10.22，PyTorch `2.9.1+cu128`（匹配预编译 C++ ABI），NumPy `1.26.4`，CUDA 12 `libnpp==12.2.5.30`，`nvblox_torch==0.0.10.dev1+cu12ubuntu22`（官方 GitHub Release `v0.0.10` wheel，内含 `sm_75`），`ultralytics=False`。

### 2. 官方权重与预编译包校验和

| 文件 | 大小 (bytes) | SHA-256（前 16 位） | 来源 |
|---|---|---|---|
| `yoloe-26s-seg.pt` | 31,072,171 | `48f24206bc8680d6` | Ultralytics 官方预训练发布 |
| `yolo26s-seg.pt` | 23,467,933 | `3da1d83e31caec96` | Ultralytics 官方预训练发布 |
| `nvblox_torch-0.0.10+cu12ubuntu22-py3-none-linux_x86_64.whl` | 55,759,444 | `9ffb308c2d94a013` | NVIDIA `nvidia-isaac/nvblox` `v0.0.10` 官方发布 |

### 3. 15A 冻结协议与数据划分

- **冻结词表与推理参数**（运行前固定，详见 `15a/15a_protocol.json`）：`imgsz=640`，`conf=0.25`，`iou=0.45`，`min_target_pixels=80`，`synonym_dedup_iou=0.65`，PIL RGB 输入避免 BGR 通道错位。
  - A1 YOLOE 固定文本提示：`('box', 'cardboard box', 'bottle', 'can', 'soda can', 'mug', 'cup', 'barrier')`；严格表 `mug->('mug',)`，预声明宽类表 `mug->('mug', 'cup')`。
  - A2 YOLO26-seg 固定 COCO 80 类：严格表仅支持 `bottle->('bottle',)`；宽类表增加 `mug->('cup',)`；其余 `box`/`can` 显式标 `unsupported_category`。
- **离线开发诊断数据集（分开统计，不作独立测试集）**：
  - `obs_replay_v1`：10 场景 × 2 视角 = **20 帧**（`box` 12 帧含纯色 4 + YCB 布丁盒 8；`mug` 8 帧全为 `ycb_025_mug`）。
  - `m2b1_obs_cache_17`：7 场景 = **17 帧**（全为纯色内置几何体：`box` 7、`bottle` 7、`can` 3）。
- **15B 统一空间与分辨率**：
  - 解析基准：已知盒体 `16×12×14 cm`（4 视角覆盖前/左/右/上，保留背面与底部未知区）与已知薄板 `2.0×24×20 cm`（4 视角覆盖前后两侧），网格中心 `(1.05, 0.0, 0.65)`，范围 `0.80×0.80×0.60 m`，输出 ESDF 分辨率 `0.010 m`（`80×80×60 = 384,000` 体素）。
  - 实景多站位：`multibase_replay_v1` 的 `C06_shelf_mug_handle_side_multibase` 与 `C10_shelf_pudding_corridor_neighbor_multibase`（每场景 4 视角真实 `T_world_optical` 与 4 个底盘位姿 `b0..b3`），网格中心 `(1.05, 0.0, 0.72)`，范围 `0.80×0.80×0.60 m`，分辨率 `0.010 m`；B1 采用 5 mm 块稀疏 TSDF（截断 30 mm）输出 10 mm ESDF，B2 采用 10 mm TSDF/ESDF（截断 3 格 = 30 mm，`max_site_distance_vox=1.0`）。

## 样本、分母、结果与异常

### 1. 15A：YOLOE vs YOLO26-seg 离线分割结果（37 帧开发诊断集）

| 方案与模式 | 全集 37 帧检出 | `obs_replay_v1` (20 帧) | `m2b1_obs_cache_17` (17 帧) | 共同支持集检出 | 检出帧均 IoU | 邻物误叠率 | 负对照误检 (支持查询) | 单帧耗时 / 峰值显存 |
|---|---|---|---|---|---|---|---|---|
| **A1 YOLOE (strict)** | 5/37 (13.5%) | 0/20 | 5/17 (均 IoU 0.9865) | `bottle` 2/7 (28.6%) | 0.9865 | 0.0000 | 0/93 (0.0%) | 15.65 ms / 191.8 MB |
| **A1 YOLOE (broad)** | **12/37 (32.4%)** | **7/20** (均 IoU 0.9441) | **5/17** (均 IoU 0.9865) | `bottle+mug` **9/15 (60.0%)** | **0.9618** | **0.0000** | **0/93 (0.0%)** | 15.65 ms / 191.8 MB |
| **A2 YOLO26 (strict)** | 0/37 (30 帧不支持) | 0/20 | 0/17 | `bottle` 0/7 (0.0%) | — | — | 0/26 (0.0%) | 12.94 ms / 167.2 MB |
| **A2 YOLO26 (broad)** | 3/37 (8.1%, 22 帧不支持) | 3/20 (均 IoU 0.9114) | 0/17 | `bottle+mug` 3/15 (20.0%) | 0.9114 | — | 0/55 (0.0%) | 12.94 ms / 167.2 MB |

**按任务目标类别细分（帧级检出数 / 分母，均 IoU 仅计已检出帧）与场景级多视角恢复**：

| 目标类别 | 总帧数 | A1 YOLOE (strict) | A1 YOLOE (broad) | A2 YOLO26 (broad) | 失败主因诊断 |
|---|---|---|---|---|---|
| `box` | 19 (obs 12 + m2b1 7) | 3/19 (IoU 0.9881) | 3/19 (IoU 0.9881) | 0/19 (`unsupported_category`) | `tbl_box20` 3/3 成功；`obs_replay_v1` 中 `ycb_008_pudding_box` 端面窄立于画面底边且叠加仿真路径追踪噪点导致 0/8，纯色 `C01/C02/shf_box15/occ_box` 0/8 |
| `bottle` | 7 (全 m2b1 纯色圆柱) | 2/7 (IoU 0.9841) | 2/7 (IoU 0.9841) | 0/7 (`not_detected`，误判 `vase`/`tie`) | 纯色无瓶颈/瓶盖的平顶圆柱缺少真实瓶体纹理，正视漏检、侧斜视恢复（`occ_bottle` 切视角恢复） |
| `can` | 3 (全 m2b1 纯色圆柱) | 0/3 | 0/3 | 0/3 (`unsupported_category`) | 纯色无标签圆柱视觉歧义极高；C09 中 `ycb_002_master_chef_can` 邻物亦未被 YOLOE 检出 |
| `mug` | 8 (全 `ycb_025_mug`) | 0/8 | **7/8 (87.5%, IoU 0.9441)** | 3/8 (37.5%, IoU 0.9114) | YOLOE 稳定将其标为 `cup`（属词表对齐问题，非漏检），4/4 场景恢复（3 场景双视全中 + C08 切视角恢复）；A2 仅 3 场景单视命中，其余误判 `vase`/`frisbee`/`fire hydrant` |

- **场景级多视角汇总（17 个场景）**：A1 YOLOE (broad) 表现为 `all_views_detected=4`、`view_switch_recovered=3`（C08、`occ_bottle`、`tbl_bottle`）、`all_views_failed=10`；A2 YOLO26 (broad) 表现为 `all_views_detected=0`、`view_switch_recovered=3`、`all_views_failed=4`、`unsupported_category=10`。
- **预测掩膜 3D 目标点云对照受控参考掩膜（重点样本摘录）**：
  - `C06_shelf_mug_handle_side__SV_front_mid`：A1 YOLOE (broad) 有效点 `24,473 / 24,852`，3D 中心差 **0.55 mm**，拟合宽度差 **+0.06 mm**；A2 YOLO26 (broad) 有效点 `24,923 / 24,852`，中心差 **0.24 mm**，宽度差 **0.00 mm**。
  - `C06_shelf_mug_handle_side__SV_left_oblique`：A1 YOLOE (broad) `12,955 / 13,194`，中心差 **0.62 mm**，宽度差 **-0.06 mm**（A2 未检出）。
  - `occ_bottle_V_side_oblique`（`bottle` 示例）：A1 YOLOE `21,372 / 21,612`，中心差 **0.13 mm**，宽度差 **+0.13 mm**。
  - `tbl_box20_V_high_front`（`box` 示例）：A1 YOLOE `21,665 / 21,774`，中心差 **0.11 mm**，宽度差 **+0.26 mm**。
  - `C02_shelf_simple_box`、`C10_shelf_pudding_corridor_neighbor`、`tbl_can_V_high_front`：A1/A2 均未检出（有效点 `0`），按协议留空绝不兜底。
- **`m2b3_synth_dataset`（180 帧）只读审计**：完整 0 缺失（tabletop 100 + shelf35 80），含 `box`(76 帧)/`can`(73)/`bottle`(86)/`barrier`(91)，**完全缺失 `mug`（0 帧）**，仅存单通道 `semantic_mask` 无独立 `instance_id`（`box` 2 帧、`barrier` 1 帧存在遮挡碎裂多连通域），且全为纯色内置几何体。**结论**：不可直接单独用于 4 类微调，后续若微调需补充 `mug`、YCB 纹理资产、多样相机噪点并保存真实 `instance_id` 掩膜。

### 2. 15B：第 1 层 ESDF 生成精度与 B1/B2 互一致性

| 基准与后端 | 观测体素 / 总数 | 局部符号准确率 | 20 cm 内 MAE (mm) | 近表面 3 cm MAE / 偏差 (mm) | 观测内部召回 / 全真实内部召回 | 已知空闲误占率 | 均帧积分耗时 / ESDF 耗时 (ms) | GPU 显存说明 |
|---|---|---|---|---|---|---|---|---|
| **解析盒体 · B1 cuRobo V2** | 12,610 / 384,000 | 92.94% | 7.18 | 8.00 / +0.93 | 38.96% / 19.23% | 0.012% | 610.8* / 2600.5* (首帧含编译) | 70.6 MB (PyTorch/Warp) |
| **解析盒体 · B2 `nvblox_torch`** | 12,628 / 384,000 | **98.35%** | **4.97** | **5.69 / +2.83** | **84.74%** / **30.99%** | 0.046% | 14.9 / 109.9 (首次) | PyTorch 9.4 MB；实测 GPU 总增量 **364.0 MB** |
| **20 mm 薄板 · B1 cuRobo V2** | 20,066 / 384,000 | 96.04% | 10.92 | 10.66 / -4.82 | **65.35%** / **80.21%** | 0.124% | 426.5* / 2136.5* | 70.6 MB |
| **20 mm 薄板 · B2 `nvblox_torch`** | 20,111 / 384,000 | **96.49%** | **8.08** | **9.37 / -2.69** | 50.00% / 50.00% | 0.206% | **0.77 / 4.60** | 同上（364.0 MB 实际 GPU 增量） |

- **B1 vs B2 多站位实景（`multibase_replay_v1` C06 / C10，4 视角）互一致性与耗时**：
  - 缓存态单次 ESDF 计算耗时：B1 约 **234–243 ms**（71.4 MB），B2 仅 **4.74–5.72 ms**（快约 40×）。
  - 共享观测区（约 77,800–78,800 体素，两后端未知/已知边界重合 >99.5%）：C06 `full_scene` 符号一致率 **95.57%**（`r=0.932`，MAD 15.68 mm）；C10 `full_scene` 符号一致率 **95.51%**（`r=0.938`，MAD 14.44 mm）；C10 `env_target_excluded` 符号一致率 **95.63%**（`r=0.936`，MAD 15.75 mm），且切片可视化（`esdf_slice_C10_*_env_target_excluded.png`）清晰显示邻物 `can` 与货架背板保持负/零障碍带、被排除目标与背面阴影维持未知斜纹而未被刻为空闲。
  - **机制差异**：B1 块稀疏 TSDF 仅在表面 `±truncation_distance` 内分配块，超过 30 mm 深处的未观测实体内部会因 `builder_esdf.py` 回落为正距离（`+edt_dist`），因此解析厚盒体内部召回低于 B2；而 B2 在 `max_site_distance_vox=1.0` 下给出更薄的零等值面与更完整的近表负内部带，且原生返回 `+100.0` 未知哨兵值。

### 3. 15B：第 2 层（活体碰撞核）与第 3 层（完整轨迹规划）核验

所有测试在同一套 `CuRoboHybridSceneAdapter`（xArm6 舒适限位 + 冻结平行夹爪 + D435 支架，初始化 3.39 s，预热 11.71 s，总峰值显存 **175.96 MB**）上执行：

| 验证层级与测试项 | 关键结果 | 判定 |
|---|---|---|
| **2A · ESDF 障碍移入/移出（B1）** | 探针 2：`out=False (0.0)` -> 自动刷新 `in=True (0.032199 m)`（与 CPU 三线性 `0.032187 m` 仅差 0.012 mm）-> 自动刷新 `back=False (0.0)` | **通过** |
| **2A · ESDF 障碍移入/移出（B2）** | 探针 2：`out=False (0.0)` -> 自动刷新 `in=True (0.034580 m)` -> 自动刷新 `back=False (0.0)` | **通过** |
| **2B · Cuboid 原地 90° 旋转缓存缺陷** | 旧无旋转签名（`force=False`）：`reloaded=False, cache_hit=True`，探针 6 仍误报 `in_collision=False`（成功复现 exp13/14 缺陷）；修复后含四元数签名（`force=False`）：自动 `reloaded=True`，探针 6 立即翻为 `in_collision=True (0.043892 m)`，与 `force=True` 逐位一致 | **通过（已修复）** |
| **2C · C06/C10 四站位同步变换 (`b0..b3`)** | 世界系 ESDF 与货架 Cuboid 同步变换至 4 组 `base_pose_w`，网格位姿与碰撞代价随站位实时变化；单次 `update_world` 约 **25–34 ms**；96 次探针查询 B1 与 B2 二值碰撞判定 **96/96 (100%) 一致**，与 Cuboid 基线（`4/4/4/5`）一致；切换 `unknown_as_occupied=True` 后碰撞探针由 `4–5` 升至 `11/12` | **通过** |
| **第 3 层 · C06 完整轨迹规划** | `cuboid_baseline`: 1261.2 ms (61 步无碰)；`b1_curobo_hybrid`: **1245.6 ms** (61 步无碰)；`b2_nvblox_hybrid`: **1228.6 ms** (61 步无碰) | **通过** |
| **第 3 层 · C10 完整轨迹规划** | `cuboid_baseline`: 1234.1 ms (61 步无碰)；`b1_curobo_hybrid`: **1226.3 ms** (61 步无碰)；`b2_nvblox_hybrid`: **1282.4 ms** (61 步无碰) | **通过** |
| **第 3 层 · 目标区障碍阻断响应** | 空旷 ESDF 下 `plan_pose` `clear_succ=True` -> 移入 B1 盒体 ESDF 阻断目标后自动刷新并拒绝穿障 `blocked_succ=False` | **通过** |

### 4. 15C：真实 15A 预测掩膜到建图与规划端联通结果（零真值掩膜回退）

| 联通角色与样本 | 15A 实际预测状态 | 提取目标 3D 点 | 下游提交闸门 | 环境 ESDF 目标区中位距离 | 环境 ESDF 邻物区中位距离 | 未知体素比例 | 规划器活体防碰 |
|---|---|---|---|---|---|---|---|
| **目标检出** (`C06` `mug`, A1 broad) | `detected_single` (conf 0.731) | 24,473 | **放行 (`True`)** | 51.37 mm（已干净排除） | — | 84.84% | 收拢无碰 / 深探触发碰 (0.0215 m) |
| **带邻物检出** (`occ_bottle`, A1 broad) | `detected_single` (conf 0.521) | 21,372 | **放行 (`True`)** | 60.66 mm（已干净排除） | **0.00 mm**（未识别 `can` 99.96% <=20 mm） | 90.17% | 正常接入 (2.2 ms) |
| **目标漏检** (`C01` `box`, A1 broad) | `not_detected` | 0 | **拦截 (`False`)** | **0.00 mm**（99.43% <=20 mm 保留为障碍） | — | 96.72% | 收拢无碰 / 深探触发碰 (0.0117 m) |
| **类别不支持** (`C10` `box`, A2 strict) | `unsupported_category` | 0 | **拦截 (`False`)** | **0.19 mm**（99.89% <=20 mm 保留为障碍） | **0.00 mm**（100% <=20 mm 保留为障碍） | 85.02% | 收拢无碰 / 深探触发碰 (0.0215 m) |

### 5. 异常与关键工程发现记录

1. **cuRobo V2 `data_voxel.py` float32 步长截断陷阱**：`Mapper.compute_esdf()` 返回 `float32(0.01) = 0.009999999776482582`，当网格维度为 `60` 时 `float32(60 * vs) / float32(vs) = 59.999996`，在 `data_voxel.py:1155` 中经 `wp.int32` 截断为 `59`，引发严重内存步长错位与规划端静默漏碰。已在 `UniformESDFGrid.to_curobo_voxel_grid()` 侧以 `nextafter` 防护并写入回归单测（不修改 `third_party/curobo`）。
2. **`nvblox_torch 0.0.10` 环境依赖与显存计量差异**：预编译轮子依赖 `numpy<1.27`、`opencv-python<4.12`、CUDA 12 `libnpp` 及 `torch==2.9.1` ABI（且原生包含 `sm_75`）；`torch.cuda.max_memory_allocated()` 仅计入 PyTorch 侧 9.4 MB，实测 `torch.cuda.mem_get_info()` 真实 GPU 显存增量为 **364.0 MB**；`esdf_integrator_max_site_distance_vox` 须保持 `1.0` 才能保留内部负距离。

## 复现命令与原始证据

- **完整可复现命令清单**：[COMMAND.md](../../../../launch/experiments/exp15_rgbd_mapping/COMMAND.md)
- **本轮新增/修改代码**：
  - 分割模块：[base.py](../../../../mobile_manipulator/perception/segmenters/base.py)、[yoloe_segmenter.py](../../../../mobile_manipulator/perception/segmenters/yoloe_segmenter.py)、[yolo26_segmenter.py](../../../../mobile_manipulator/perception/segmenters/yolo26_segmenter.py)、[segmentation.py](../../../../mobile_manipulator/perception/segmentation.py)
  - 建图模块：[esdf_grid.py](../../../../mobile_manipulator/perception/mappers/esdf_grid.py)、[curobo_mapper.py](../../../../mobile_manipulator/perception/mappers/curobo_mapper.py)、[nvblox_mapper.py](../../../../mobile_manipulator/perception/mappers/nvblox_mapper.py)、[factory.py](../../../../mobile_manipulator/perception/mappers/factory.py)、[mapping.py](../../../../mobile_manipulator/perception/mapping.py)
  - 规划适配与缓存修复：[grasp_planner.py](../../../../mobile_manipulator/planning/curobo/grasp_planner.py)、[esdf_scene_adapter.py](../../../../mobile_manipulator/planning/curobo/esdf_scene_adapter.py)
  - 单元测试：[test_exp15_segmenters_mappers_and_scene_cache.py](../../../../tests/perception/test_exp15_segmenters_mappers_and_scene_cache.py)（6/6 通过）及既有回归 [test_modular_registry_and_switching.py](../../../../tests/integration/test_modular_registry_and_switching.py)（10/10 通过）
- **原始时间戳产物根目录**：`generated/experiments/exp15_rgbd_mapping/20261223_141637_rgbd_mapping/`（内含完整 `manifest.sha256` 校验文件）：
  - 环境与权重溯源：`env_and_weights_provenance.json`
  - 15A：`15a/15a_protocol.json`、`15a/15a_summary.json`、`15a/15a_full_results.json`、`15a/15a_m2b3_synth_audit.json`、`15a/pred_masks/`、`15a/visuals/`（33 张四联叠加图）
  - 15B：`15b/b1_curobo/b1_curobo_report.json`、`15b/b2_nvblox/b2_nvblox_report.json`、`15b/planner_verify/15b_planner_verify_report.json`、`15b/planner_verify/visuals/`（6 张 B1/B2/差值 ESDF 切片图）
  - 15C：`15c/15c_bridge_report.json` 及 4 组标准化环境 ESDF `.npz/.meta.json`

## 复核状态与遗留问题

- **当前复核状态**：**待复核**（等待 Codex 独立技术复核；未改动四份根目录长期文档，未执行任何 Git 写操作）。
- **本轮定向处理的 4 项建图相关遗留问题状态**：
  1. **cuRobo 场景缓存遗漏物体旋转变化**：已在 `grasp_planner.py` 与 `esdf_scene_adapter.py` 中引入规范化四元数签名，经离线单测与 GPU 活体碰撞核测试（2B）双重闭环验证。
  2. **地图更新后规划器是否真正读取最新碰撞几何**：已在同一 xArm6 cuRobo V2 规划器上通过 2A/2B/2C 与第 3 层阻断规划验证 B1 与 B2 均被活体碰撞核与轨迹优化器真实读取。
  3. **目标未识别时保留环境障碍信息**：已在 15C 中用零真值回退的真实漏检与类别不支持样本验证未识别物体、邻物障碍与未知空间完整保留，且下游拦截无目标抓取。
  4. **新增观测与缓存完整溯源元数据**：`UniformESDFGrid`、15A 预测掩膜缓存与全部报告 JSON 均强制写入坐标系、单位、轴序、符号约定、视角顺序、数据来源、实际算法/权重版本与哈希。
- **保留未解决、留待后续阶段处理的遗留问题**：
  1. `box`、`can` 与纯色 `bottle` 的仿真/YCB 域差导致预训练召回不足，后续需按需构建含 `mug`、YCB 纹理与真实 `instance_id` 的仿真数据集开展有针对性的小规模微调，并在独立验证集上复测。
  2. 在线实机/仿真闭环中尚未接入机械臂本体自遮挡掩膜过滤（`robot_body_mask_applied=False`）与 B2 跨进程在线零拷贝桥接；若后续主推单一低依赖在线链路，建议先以 B1（`env_curobo` 同进程零序列化）为主并用 B2 作高精度/高速对照或独立建图节点。
  3. 既有 exp13/exp14 独立复核记录的抓姿候选生成、规划失败细分诊断、活动邻物接触分类等非建图遗留问题仍完整保留，不因本轮结束而被忽略。
