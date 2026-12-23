# M2B-3（Exp03B-3）轻量语义分割统一接口与小规模真物理闭环可行性验证报告

- **日期**：2026-12-16
- **里程碑**：`M2B-3`（`exp03b_observed_grasp_candidates` 第三子步，标志着 `M2B` 全部收口）
- **核心模块**：
  - 统一可插拔 2D 分割接口与轻量 PyTorch 语义分割器：[segmenter.py](../../../../mobile_manipulator/perception/segmenter.py)
  - 纯在线零真值观测候选管线（已集成 `target_class` 映射与 `target_found=False` 安全中止）：[observed_grasp_candidates.py](../../../../mobile_manipulator/perception/observed_grasp_candidates.py)
  - 显式在线可观测特征白名单（新增 `seg_target_confidence`）：[grasp_executor_6dof.py](../../../../mobile_manipulator/tasks/grasp_executor_6dof.py)
- **实验脚本**：
  - 独立随机化合成数据采集：[collect_m2b3_synth_data.py](../../../../launch/experiments/exp03b_observed_grasp_candidates/collect_m2b3_synth_data.py)
  - 轻量 PyTorch 模型训练：[train_m2b3_segmenter.py](../../../../launch/experiments/exp03b_observed_grasp_candidates/train_m2b3_segmenter.py)
  - 17 帧未参与训练历史缓存离线接口评测：[run_exp03b3_eval_cache.py](../../../../launch/experiments/exp03b_observed_grasp_candidates/run_exp03b3_eval_cache.py)
  - 6 组真实 PhysX 视觉闭环验证：[run_exp03b3_physx.py](../../../../launch/experiments/exp03b_observed_grasp_candidates/run_exp03b3_physx.py)
- **原始产物目录（Git 忽略）**：
  - 独立合成数据集（180 帧）：`generated/experiments/exp03b_observed_grasp_candidates/m2b3_synth_dataset/`
  - 最优权重与训练日志：`generated/experiments/exp03b_observed_grasp_candidates/m2b3_checkpoints/best_lite_unet.pt`
  - 17 帧历史缓存评测：`generated/experiments/exp03b_observed_grasp_candidates/20261216_145600_m2b3_cache17_eval/`
  - 开放桌面 4 组 PhysX：`generated/experiments/exp03b_observed_grasp_candidates/20261216_145937_m2b3_physx_tabletop/`
  - 35 cm 货架 2 组 PhysX：`generated/experiments/exp03b_observed_grasp_candidates/20261216_150222_m2b3_physx_shelf35/`

---

## 一、实验定位、相机型号更正与红线约束

1. **阶段定位（严格控制范围，不扩大为独立视觉课题）**：
   - 验证“**真实学习型 2D 分割前端 -> 单帧 D435 深度反投影与几何拟合 -> 零真值 6-DoF 规划 -> 真实 PhysX 抓取/货架抽出**”全链路接口贯通与端到端可行性；
   - 不安装 `ultralytics`，完全复用现有 PyTorch 环境（`torch 2.7.0+cu128` / `torchvision 0.22.0+cu128`）；
   - 符合论文任务定义（**给定目标类别、且场景内目标类别单实例**），采用**轻量语义分割**输出 `target_mask`（目标类像素）与 `obstacle_mask`（其余前景物体像素），并预留 `InstanceSegmenter` 扩展位供后续同类多实例场景替换。
2. **相机型号与内参记录（同步更正）**：
   - 实车腕部相机确认为 **RealSense D435**（无内置 IMU；底盘定位由独立 WIT IMU + MID360 + Cartographer 提供），后续文档与日志统一使用 **D435**，历史 M2A/M2B-1/M2B-2 原始数据保持不动，保留 `flip_180` 相机支架非对称掌部碰撞修正。
   - 记录仿真与实车内参微小近似差异（备查 M5 实车迁移）：实车标定 `fx=610.180, fy=610.833, cx=314.694, cy=247.336`；当前 Isaac Sim 针孔相机采用方形像素与居中主点近似，实际渲染返回 `fx=fy=610.507, cx=320.000, cy=240.000`；在线反投影严格使用帧返回实际 `K`。
3. **显式信息边界、零真值隔离与防过拟合纪律**：
   - **已知自本体与静态环境**：机器人底盘局部位姿、机械臂关节状态、相机内外参与手眼标定外参、以及已知静态固定结构（`Table` / `Shelf`）；
   - **未知动态场景**：目标物体与动态障碍物的真实三维位姿、尺寸与碰撞体（在线阶段严禁读取）；
   - 统一分割接口显式传入 `target_class`：`result = segmenter.predict(rgb=image, target_class="bottle")`，返回 `target_mask`、`obstacle_mask`、`target_confidence`、`target_found`、`segmentation_metadata`；
   - 几何家族先验仅由 `target_class_to_shape_family(target_class)` 映射（`box -> cuboid`、`can/bottle -> cylinder`），**严禁在线读取场景真值规格（`runtime.scene.specs`）**；在线执行门控仅依赖 `selected is not None`（已修正复核发现的 `spec.expect_target_present` 误入执行判断问题，确保其严格仅用于离线评测；本轮实测 `L4` 因 `target_found=False` 原本 `selected=None`，结论不变）；
   - 17 帧 M2B-1 历史缓存**严禁用于训练，也未针对这 17 帧反复调参**，仅作一次性接口评测；正式 Ch.3 训练集留待 M2C 独立一体化同色货架与丰富物体实例完成后构建。
   - **向 M2C 过渡语义**：M2B-3 为单步固定视角闭环，故 `target_found=False` 直接跳过抓取结束本步；从 **M2C** 起，`target_found=False` **仅禁止当前抓取**，绝不默认终止整个任务，保留继续调整视角观察与重定位底盘的决策权。

---

## 二、统一分割接口与独立随机化训练概要

### 1. 可插拔后端架构（[segmenter.py](../../../../mobile_manipulator/perception/segmenter.py)）
- `OracleSegmenter`：仿真实例真值适配器（理想感知上界对照）；
- `DegradedSegmenter`：封装 M2B-2 `sensor_degradation`（参数化掩膜退化基准）；
- `SemanticSegmenter`：纯 RGB 轻量 PyTorch 语义分割器，支持 `lite_unet`（默认：深度可分离 4 级编码器-解码器 + 轻量 `LiteASPP` 多尺度空洞上下文，**343,621 参数**，输入 `240×320` 双线性上采样回 `480×640`）与 `lraspp_mobilenet_v3_large`（`torchvision` 架构同接口支持）；
- `InstanceSegmenter`：面向未来同类多实例（如 YOLO-seg）的扩展适配位。

### 2. 独立合成数据采集与训练（零接触 17 帧缓存）
- **采集规模**：总计 **180 帧**完全独立的随机化合成帧（`100` 开放桌面 `seed=2026` + `80` 35 cm 货架 `seed=2027`），按场景分层划分 **151 帧训练 / 29 帧内部验证**。
- **随机化维度**：
  - 物体数量 `0..4` 随机激活（含空桌/空货架负样本、单物体、多物体与 48% 概率构造的前置局部遮挡对），随机化 `(x, y, yaw)`；
  - 随机化底盘位姿 `(x, y, yaw)` 与无碰多角度腕部观察构型（72% 穹顶随机 Look-at IK + USD 碰撞校验，28% 锚点大幅扰动）；
  - 实时随机化各物体与桌板/货架顶板 `PreviewSurface diffuseColor`（HSV 色相 `±27°`、饱和度 `0.60–1.35×`、明度 `0.55–1.35×`）及 `/World/Light` 平行光强度（`1600–4800`）、色温与 `xformOp:orient` 入射角度。
- **训练配置与内部验证结果**：RTX 2060 CUDA 训练 `120 epochs`（`155.4 s`），采用均衡类别权重交叉熵 `[1.0, 1.8, 1.8, 1.8, 1.8]` + Soft Multi-Class Foreground Dice 损失与 GPU 向量化几何/光度/擦除增强。
  - 内部 29 帧随机化验证集最优前景 `mIoU = 0.7124`（`background=0.9707`, `box=0.4915`, `can=0.7388`, `bottle=0.8230`, `barrier=0.7962`）；
  - 纯 CPU 端到端 `predict()` 推理基准（含预处理、前向、上采样、连通域去噪）：均值 **`63.3 ms/帧`**（p95 `71.7 ms`）。

---

## 三、未参与训练的 17 帧 M2B-1 缓存一次性离线接口评测（纯 CPU）

在严格未参与训练、也未据此反复调参的 17 帧历史缓存上，将 `SemanticSegmenter`（纯 RGB + `target_class`）与 `OracleSegmenter` 接入同一零真值规划管线（`K=16`）进行配对评测：

| 评测指标 | `SemanticSegmenter` (`lite_unet`, CPU) | `OracleSegmenter` 对照 | 说明 |
| :--- | :---: | :---: | :--- |
| 目标检出率（17 帧正样本） | **17/17 (100.0%)** | 17/17 (100.0%) | 无漏检 |
| Target IoU（均值 / 中位数 / 最小） | **0.8922 / 0.9454 / 0.5274** | 1.000 / 1.000 / 1.000 | Precision `0.9625` / Recall `0.9205` |
| 真实前置遮挡 4 帧 Obstacle IoU 均值 | **0.9220**（范围 `0.833–0.986`） | 1.000 | 注：全 7 含障碍帧均值为 `0.5583`，其余 3 帧为边缘停放闲置物体仅露极小边角 |
| 缺席类别严格拒识率（无遮挡帧 20 次查询） | **19/20 (95.0%)** | — | 全 32 次非激活查询拒识 `30/32 (93.75%)`；唯一严格误检为 `tbl_box20_V_high_front` 将纸盒阴影侧面误检为 `can` |
| 纯 CPU 单帧端到端推理耗时（均值 / p95） | **73.1 ms / 83.4 ms** | — | 约 `13.7 FPS`，满足无独显 NUC 周期性感知需求 |
| 下游几何拟合有效率 | **16/17 (94.1%)** | 17/17 (100.0%) | `occ_box_V_occ_front` 因遮挡下拟合退化直接安全退出 |
| 下游目标中心误差（均值 / 中位数） | **4.71 mm / 1.60 mm** | 3.83 mm / 1.58 mm | 水瓶/罐头均值 `<1.7 mm`，货架双任务误差几乎贴合 Oracle |
| 下游目标宽度误差均值 | **3.19 mm** | — | — |
| **Top-1 离线真值复核通过率** | **14/17 (82.4%)** | **16/17 (94.1%)** | 与 Oracle 差异全部来自 `tbl_box20` 高位/侧斜 2 帧 |

**关键观察（真实暴露单视角视觉退化与视角依赖）**：
- `bottle`（5 帧桌面 + 2 帧货架）与 `can`（3 帧）的 Target IoU 均在 **`0.902–0.994`**，下游中心误差 `0.32–1.98 mm`，**10/10 全部通过 Top-1 离线真值复核**；
- 35 cm 货架内 `shf_box15` 两视角 Target IoU 达 **`0.966 / 0.935`**，均通过 Top-1 离线真值复核；
- 唯一显著退化出现在**旧木桌上的瓦楞纸盒**（`tbl_box20_V_high_front` `tIoU=0.527`，`tbl_box20_V_side_oblique` `tIoU=0.644`）：由于浅棕纸盒与棕色木桌颜色接近且阴影侧面部分混类为 `can`，中心误差由 `1.81 / 2.22 mm` 升至 `16.04 / 12.85 mm` 导致离线复核失败；而同一纸盒切换至 `V_low_front` 后 `tIoU` 升至 **`0.893`** 并通过复核。此外，这两帧失败时分割置信度仍高达 `0.936–0.947`，再次印证单靠启发式阈值/单一置信度难以可靠判别真实抓取风险（直接呼应 Ch.3 学习型可执行性评价与 M2C 独立同色货架 + 多视角融合）。

---

## 四、6 组小规模真实 PhysX 视觉闭环验证（全零真值在线规划）

在未见过的物体摆放位置下运行 **6 组真实 PhysX 闭环**（`SemanticSegmenter` 运行于纯 CPU，在线仅输入实渲染 D435 RGB-D 与任务指定 `target_class`，几何先验完全由 `target_class_to_shape_family` 映射；所有候选通过 `OBSERVABLE_CANDIDATE_FEATURE_WHITELIST` 严格校验）：

| # | 用例名称 | 场景与特殊条件 | `target_class` | 检出 / 置信度 | 离线 `tIoU` / `oIoU` | 中心 / 宽度误差 | 规划可行数 | 真实 PhysX 执行与结果 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `L1_tbl_box_nominal` | 开放桌面纸盒（高位正视，木桌低对比度） | `box` | `1` / `0.942` | `0.521` / `0.000` | `29.52 / 39.33 mm` | `0/16` | **安全规划拒绝**（未动臂，`executed=False`，`physOK=None`，`col=None`） |
| 2 | `L2_tbl_bottle_color_light_shift` | 开放桌面水瓶（**材质偏色 + 暗斜光照**） | `bottle` | `1` / `0.989` | **`0.984`** / `0.000` | `0.34 / 1.85 mm` | `12/16` | **PHYS_PASS**（`dz=12.7 cm`，2s 稳定悬停，`col=False`） |
| 3 | `L3_tbl_occ_bottle_by_can` | 开放桌面**前置罐头局部遮挡**水瓶 | `bottle` | `1` / `0.991` | **`0.980`** / **`0.901`** | `0.47 / 1.62 mm` | `7/16` | **PHYS_PASS**（`dz=12.8 cm`，无碰绕过前置罐头，`col=False`） |
| 4 | `L4_tbl_target_not_found` | 桌面仅盒/罐、请求缺席类别（**未检出负例**） | `bottle` | **`0`** / `0.000` | `1.000` / `0.838` | `—` | `0/0` | **SAFE_REJECT (`L0_target_not_found`)**（0 动臂，`executed=False`，`physOK=None`） |
| 5 | `L5_shf35_bottle_extract` | 35 cm 货架水瓶微抬+水平抽出 | `bottle` | `1` / `0.992` | **`0.981`** / `—` | `0.49 / 1.79 mm` | `2/16` | **PHYS_PASS**（`dz=12.1 cm`，抽出净空 `+32.8 mm` / 悬停净空 **`+28.9 mm`**） |
| 6 | `L6_shf35_occ_box_extract` | 35 cm 货架**前侧罐头遮挡**纸盒微抬抽出 | `box` | `1` / `0.982` | **`0.951`** / **`0.990`** | `7.28 / 1.32 mm` | `2/16` | **PHYS_PASS**（`dz=12.2 cm`，抽出净空 `+21.9 mm` / 悬停净空 **`+19.6 mm`**） |

### 汇总与审计复核结果
- **目标存在用例（5 组）**：端到端真实物理抓取成功 **`4/5`**（进入物理执行后条件成功率 **`4/4 (100%)`**，真实物理碰撞 **`0`**）；其中 35 cm 受限货架 2 组（含前侧罐头遮挡纸盒）在严格 3D 姿态几何包络最远点抽出判据下均以 `+19.6 / +28.9 mm` 悬停余量完整通过；
- **颜色/光照偏移验证（`L2`）**：脱离默认颜色与光照后仍实现 `tIoU=0.984`、`cErr=0.34 mm` 一次抓成，证明轻量语义分割摆脱了硬编码 HSV 颜色脆弱性；
- **目标缺席安全中止验证（`L4`）**：正确将桌面纸盒与罐头识别为障碍（`oIoU=0.838`），目标水瓶输出 `0` 像素、`target_found=False`，安全中止于 `L0_target_not_found`（0 规划、0 动臂）；
- **单视角视觉退化诚实保留（`L1`）**：旧木桌高位俯视棕色纸盒复现了 17 帧离线测试中的同源低对比度分割退化（`tIoU=0.521`、`wErr=39.3 mm`），但在线零真值规划器正确拦截无可行解（0 物理碰撞），而同一纸盒在 35 cm 货架内（`L6`）取得 `tIoU=0.951` 并完成带遮挡抽出；
- **候选数据集白名单与标签审计**：累计保存 **80 条**候选记录（`4` 条已执行、`76` 条未执行），自动化复核 **80/80 全部通过 `OBSERVABLE_CANDIDATE_FEATURE_WHITELIST` 校验**（含在线可观测 `seg_target_confidence`，完全隔离 `offline_target_mask_iou` 至 `experiment_metadata`），全部 `76` 条未执行候选严格满足 `physical_grasp_success=None` 且 `physical_collision=None`。

---

## 五、M2B 总结论与下一步（进入 M2C）

至此，**M2B（M2B-1 / M2B-2 / M2B-3）全部收口**：
1. 已建立完整的**零真值隔离单帧视觉到 6-DoF 物理抓取前端**（统一 `BaseSegmenter` 接口 + 轻量 PyTorch `SemanticSegmenter` + 类别先验映射 + 互斥三态可见性 + 统一有限指长局部宽度 + `flip_180` 对齐掌部校验 + 显式特征白名单）；
2. 已通过 M2B-2（476 组配对噪声矩阵 + 32 组 PhysX）与 M2B-3（17 帧离线评测 + 6 组真物理闭环）系统揭示单视角观测在受限/遮挡场景下的精度塌缩与静态几何不确定度失准现象；
3. **下一步立即转入 M2C（`exp03c_occlusion_fusion_maps`）**：
   - 新建**独立一体化、颜色材质一致的货架场景模型**（含可配置侧壁/背板、丰富非规则物体实例、移出无关闲置物体，保留旧桌面与 M2A.5 临时货架不动）；
   - 正式纳入固定局部 **`task_frame`** 与统一 **`BasePoseProvider`**（首版仅实现仿真理想位姿，不引入 ICP/定位网络）；
   - 实现**静止底盘机械臂 FK 与相机外参多视角融合**与双轨空间表达（工作区 2.5D BEV + 目标局部 `50×50×50 cm @ 10 mm` 互斥三态 3D 占据栅格），明确 `target_found=False` 仅禁当前抓取不终止任务，构造 S1–S7 工况并启动正式 Ch.3 数据集构建。
