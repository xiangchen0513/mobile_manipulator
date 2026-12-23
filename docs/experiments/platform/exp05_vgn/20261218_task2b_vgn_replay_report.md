# 任务 2B：官方 VGN 预训练模型复现、接入与 10 组同观测 A/C/VGN 对照报告

- **日期**：2026-12-18
- **仓库分支 / 基线提交**：`research/active-view-ppo` @ `3bc54a2e8182d27704e3da9fef46da33f487ddf3`
- **上游源码、版本、许可与权重溯源**：
  - 上游仓库：[ethz-asl/vgn](https://github.com/ethz-asl/vgn)，独立只读克隆至 `third_party/vgn/`，固定提交 `d7af0622433f52ae88ebe81533f12b46b33e951a`（零修改，目录已入 `.gitignore`）。
  - 代码许可：**BSD-3-Clause**（`third_party/vgn/LICENSE`）。
  - 官方预训练权重：取自上游 README 提供的 Google Drive 链接（`1MysYHve3ooWiLq12b58Nm8FWiFBMH-bJ`），落盘至非源码目录 `generated/weights/vgn/`（压缩包未附独立权重许可文件，沿用上游科研使用条款）：
    - `generated/weights/vgn/data.zip`（6,522,850 B），SHA256：`00645654bebeddd82d6309c52e4808a09577c0e56bf64cc72a76a9fc24578029`
    - `generated/weights/vgn/data/models/vgn_conv.pth`（`ConvNet`, `313,238` 参数），SHA256：`ba3391d0805e9c9b178cd18106866313cee808ff2b654f689663e92a814cec4b`
- **本轮验证层级**：官方预训练模型零微调直接推理（Pretrained Inference Only，RTX 2060 CUDA，独立 `env_curobo` 环境）。
- **新增平台适配代码与实验脚本**：
  - 纯在线 TSDF 积分与 VGN 适配器：[vgn_grasp_generator.py](../../../../mobile_manipulator/perception/vgn_grasp_generator.py)
  - 夹爪约定校准：[grasp_interface.py](../../../../mobile_manipulator/perception/grasp_interface.py)（核实并固定 `vgn_giga_panda` 为指根原点 `+38 mm` 映射）
  - 上游与坐标自检：[verify_vgn_upstream_and_adapter.py](../../../../launch/experiments/exp05_vgn/verify_vgn_upstream_and_adapter.py)
  - 10 组同观测 A/C/VGN 对照：[run_task2b_vgn_vs_ac_replay.py](../../../../launch/experiments/exp05_vgn/run_task2b_vgn_vs_ac_replay.py)
  - 深度失败归因与 VGN×cuRobo 挽救诊断：[diagnose_task2b_vgn_gaps.py](../../../../launch/experiments/exp05_vgn/diagnose_task2b_vgn_gaps.py)
  - 纯在线前向工作空间锥 Pre-NMS 适配对照：[test_vgn_front_hemi_adaptation.py](../../../../launch/experiments/exp05_vgn/test_vgn_front_hemi_adaptation.py)
- **原始归档数据与可视化**：
  - [vgn_upstream_sanity_verification.json](../../../../generated/experiments/exp05_vgn/vgn_upstream_sanity_verification.json)
  - [task2b_vgn_vs_ac_summary.json](../../../../generated/experiments/exp05_vgn/task2b_vgn_vs_ac_summary.json)
  - [task2b_vgn_failure_attribution.json](../../../../generated/experiments/exp05_vgn/task2b_vgn_failure_attribution.json)
  - [task2b_vgn_front_cone_adaptation.json](../../../../generated/experiments/exp05_vgn/task2b_vgn_front_cone_adaptation.json)
  - 2v TSDF 与候选投影图：[fig1_vgn_tsdf_and_grasps_overview.png](../../../../generated/experiments/exp05_vgn/figures/fig1_vgn_tsdf_and_grasps_overview.png)

---

## 一、核心结论摘要（严格区分：原仓推理 / 平台适配 / 真实物理）

1. **输入对齐与原生预训练验证（2B.1 & 2B.2）**：
   - 按 `third_party/vgn/src/vgn/vis.py`、`simulation.py`、`hand.urdf`（`panda_hand` COM `z=+40 mm`、`T_body_tcp=+22 mm`、`panda_finger_joint=+58.4 mm`）逐项核对，确认 VGN 抓姿原点位于**指根/掌前缘**（`+Z` 接近、`+Y` 闭合、Panda 指长 `50 mm`），并将平台 `vgn_giga_panda` 约定更新为 `origin_type='finger_base', origin_to_grasp_center_m=0.038`（令本平台指尖落在 `+58.0 mm`、掌前缘落在 `-0.85 mm`）。
   - 无 Open3D 环境下实现的 `NumpyUniformTSDFVolume` 逐行对齐 Open3D `UniformTSDFVolume.cpp`（`ray_mult` 校正 + 仅提取 `-0.98 ≤ tsdf < 0.98` 窄带、远自由空间置 `0.0`），在 `C01` 实测零交叉 `x = 1.0123 m` vs 点云前表面 `1.0120 m`（**误差 0.3 mm**）。
   - 合成桌面 3 视角（45° 俯视）50×50×80 mm 方盒自检：VGN 稳定检出 1 个高分抓姿（`score = 0.9889`, `width = 60.2 mm`），`l1_ok=True, col_ok=True, expected_clamp_pts = 2,170`，证明模型加载、TSDF 构造与夹爪坐标变换无误。
2. **原仓未改 NMS 在本平台 `obs_replay_v1` 上的表现与精确归因（2B.3）**：
   - 在完全不修改上游 `select(max_filter_size=4)`、禁用图元拟合（`est_geometry=None`）、禁用 RM4D 硬过滤、采用纯在线目标点云 AABB `held_spec` 代理下：**原仓 VGN（`th=0.90/w70` 与 `th=0.50/w80`）在 10 组 × 1v/2v 中仅于 `C01_table_simple_box (2v)` 产出 1 个规划通过解（`1/10`）**，其余 9 组全部 `0` 解（自研规划器与 cuRobo 均仅通过 `C01 2v`）。
   - 遵循任务单要求，**未据此否定 VGN 论文**，而是逐层排查并定位到**三大结构性分布/构型失配**：
     1. **360° 无方向 3D NMS 压制前向解（最主要原因）**：VGN 在桌面 360° 顶视半球（`theta ∈ [0°, 45°]`）训练，而本平台机械臂必须从前方（`-X → +X`）斜/侧进入受限货架。统计全部 20 轮 84 个目标关联原生峰值：**53.6%（45/84）从货架背面接近（`|az| > 90°`）**、**27.4%（23/84）为陡俯视（`pitch < 35°`）**，仅 **19.0%（16/84）** 属于前向斜/侧抓；然而检查 2v 全量密集质量体素（`qual ≥ 0.50`）发现，**每组场景原本存在 212–598 个高分前向斜/侧抓体素（占 26%–59%）**，只是在 30×30×30 mm 立方体 NMS 内被近旁更高分的背向/顶视峰值彻底吞掉！
     2. **冻结厚指（`32.0 × 31.9 mm`）与 VGN 宽预测在 `025_mug` 上的冲突**：VGN 在 `C05–C08`（1v & 2v）全部 43 个目标关联候选的预测宽度为 **`39.8–60.0 mm`（中位 `52.4 mm`，`0/43` 小于 `35 mm`）**——`7.5 mm` 粗体素与 `30 mm` 截断将 `~5 mm` 薄杯壁模糊成厚棱。离线交叉对比表明：同一批 43 个候选中，**`11/43` 对 Franka Panda 薄指（`18 × 10 mm`）几何有效**，但换成本平台 `32.0 × 31.9 mm` 冻结厚指后，`35/43` 在 Stage 2 即因 `col:finger_early_hit_target` 被拦截，仅 `1/43` 通过精确网格 `offline_v2`（且为 `pitch=17.7°` 陡俯视、舒适 IK 不可达）。即使加密峰值（`th=0.30, nms=2, margin=10 mm`），`C05–C08` 仍 `0/4` 获得 `v2=True` 的杯沿可行解。
     3. **低平前视 TSDF 窄带偏置导致抓姿偏浅（真实 PhysX 关键反例，详报见 2C）**：低平前视相机以近掠射角扫过物体顶面，在物体前方形成厚 `30 mm` 窄带而顶面仅 `~9 mm`，诱使按顶视分布训练的 VGN 将抓心落在前上棱角外侧（`tip` 仅探入盒体 `0.9–6.3 mm`），致使在线规划与 `offline_v2` 碰撞复核均通过（`v2=True`），但在真实 PhysX 闭合时发生夹空或前棱倾倒（详见 2C 报告）。
3. **纯在线前向工作空间锥 Pre-NMS 平台适配效果（零真值、零重训）**：
   - 保持上游 `predict()+process()` 与权重 100% 不动，仅在 `select(NMS)` 前根据机器人已知基座朝向施加前向锥掩膜（`|az| ≤ 70°, pitch ≥ 35°`，桌面 `≥ 30°`）：规划通过场景数立即由 **`1/10` 跃升至 `6/10`**（`C01 2v / C02 1v / C03 1v&2v / C04 1v&2v / C09 1v&2v`，**并且包含解析 A/C 全挂 `0/18` 的通道阻塞例 `C10 2v`**，自研与 cuRobo 均同步产出 `v2=True` 轨迹！），而 `025_mug`（`C05–C08`）仍为 `0/4`。
4. **纯在线目标关联与推理效率**：在含邻物场景 `C09/C10` 上，纯在线目标点云走廊关联拦截了 `36/47` 个非目标/邻物候选（如 `C09 2v` 从 `23` 个原始全场景预测中精准筛掉 `22` 个落在前遮挡罐头上的候选，零错误对象进入规划）；RTX 2060 单次推理总耗时中位 **`37.9 ms`**（TSDF `10.9 ms` + 3D CNN `24.4 ms` + 目标关联 `1.9 ms`，范围 `32.6–50.9 ms`），显著快于解析 `C` 生成（`83.5 ms`）。

---

## 二、10 组 `obs_replay_v1`（1v & 2v）逐例对照总表

统一口径：`K=16` 规划上限、固定底盘 `(0.28, 0, 0)`、起始态 `q_home`、统一独立 Stage 2 碰撞审计与持物代理校验。A/C 采用既定 `RM4D > 0.05` 基线；VGN 原仓（`VGN90 / VGN50`）与前向锥适配（`VGN-FC`）均**关闭 RM4D 过滤、保持模型原生质量分降序**（另列 `VGN50+RM4D` 对照）。括号内数字为事后离线精确网格 `offline_v2=True` 个数。

### 2.1 单视角（1v：`SV_front_mid`）

| 场景 ID | `A` 居中<br>(原/进/可行) | `C` 非居中<br>(原/进/可行) | `VGN90` 原仓<br>(全/标/S2/可行) | `VGN50` 原仓<br>(全/标/S2/可行) | **`VGN-FC` 前向锥适配**<br>(全/标/S2 \| Self / cuRobo) | VGN 生成耗时 (ms) |
|---|---:|---:|---:|---:|---|---:|
| `C01` 桌面轻盒 | 34 / 16 / **11** (11) | 50 / 16 / **11** (11) | 2 / 2 / 2 / 0 | 4 / 3 / 3 / 0 | 2 / 2 / 2 \| Self=0, cuRobo=0 | 41.8 |
| `C02` 货架轻盒 | 34 / 16 / **11** (11) | 50 / 16 / **11** (11) | 2 / 2 / 2 / 0 | 4 / 3 / 3 / 0 | 2 / 2 / 2 \| **Self=1(1), cuRobo=1(1)** | 44.8 |
| `C03` 桌面长盒 | 18 / 15 / **9** (9) | 29 / 16 / **8** (8) | 3 / 2 / 2 / 0 | 3 / 2 / 2 / 0 | 3 / 2 / 1 \| **Self=1(1), cuRobo=1(1)** | 37.2 |
| `C04` 货架长盒 | 18 / 15 / **9** (9) | 29 / 16 / **8** (8) | 3 / 2 / 2 / 0 | 3 / 2 / 2 / 0 | 2 / 2 / 1 \| **Self=1(1), cuRobo=1(1)** | 36.6 |
| `C05` 桌面杯(侧把) | 3 / 0 / 0 | 3 / 0 / 0 | 0 / 0 / 0 / 0 | 6 / 6 / 2 / 0 | 3 / 3 / 1 \| Self=0, cuRobo=0 | 42.2 |
| `C06` 货架杯(侧把) | 2 / 0 / 0 | 2 / 0 / 0 | 0 / 0 / 0 / 0 | 5 / 5 / 1 / 0 | 3 / 3 / 0 \| Self=0, cuRobo=0 | 34.7 |
| `C07` 桌面杯(背把) | 2 / 0 / 0 | 2 / 0 / 0 | 2 / 2 / 0 / 0 | 4 / 3 / 1 / 0 | 5 / 4 / 0 \| Self=0, cuRobo=0 | 38.4 |
| `C08` 货架杯(背把) | 2 / 0 / 0 | 2 / 0 / 0 | 4 / 4 / 1 / 0 | 5 / 4 / 1 / 0 | 7 / 6 / 1 \| Self=0, cuRobo=0 | 38.2 |
| `C09` 货架视线邻物 | 18 / 15 / **5** (5) | 29 / 16 / **4** (4) | 3 / 2 / 2 / 0 | 4 / 2 / 2 / 0 | 4 / 1 / 1 \| **Self=1(1), cuRobo=1(1)** | 32.6 |
| `C10` 货架通道邻物 | 18 / 0 / 0 | 29 / 2 / 0 | 0 / 0 / 0 / 0 | 8 / 3 / 1 / 0 | 4 / 1 / 0 \| Self=0, cuRobo=0 | 35.6 |

### 2.2 双视角（2v：`SV_front_mid + SV_left_oblique`）

| 场景 ID | `A` 居中<br>(原/进/可行) | `C` 非居中<br>(原/进/可行) | `VGN90` 原仓<br>(全/标/S2/可行) | `VGN50` 原仓<br>(全/标/S2/可行) | **`VGN-FC` 前向锥适配**<br>(全/标/S2 \| Self / cuRobo) | VGN 生成耗时 (ms) |
|---|---:|---:|---:|---:|---|---:|
| `C01` 桌面轻盒 | 24 / 16 / **7** (7) | 38 / 16 / **8** (8) | 1 / 1 / 1 / **1** (1) | 5 / 4 / 3 / **1** (1) | 1 / 1 / 1 \| **Self=1(1), cuRobo=1(1)** | 41.6 |
| `C02` 货架轻盒 | 24 / 16 / **7** (7) | 38 / 16 / **8** (8) | 1 / 1 / 0 / 0 | 6 / 5 / 4 / 0 | 1 / 1 / 0 \| Self=0, cuRobo=0 | 36.6 |
| `C03` 桌面长盒 | 1 / 1 / **1** (1) | 19 / 16 / **9** (9) | 8 / 6 / 6 / 0 | 8 / 6 / 6 / 0 | 3 / 2 / 1 \| **Self=1(1), cuRobo=1(1)** | 40.5 |
| `C04` 货架长盒 | 1 / 1 / **1** (1) | 19 / 16 / **9** (9) | 8 / 5 / 5 / 0 | 9 / 5 / 5 / 0 | 4 / 1 / 1 \| **Self=1(1), cuRobo=1(1)** | 41.1 |
| `C05` 桌面杯(侧把) | 2 / 0 / 0 | 2 / 0 / 0 | 0 / 0 / 0 / 0 | 7 / 7 / 1 / 0 | 3 / 3 / 0 \| Self=0, cuRobo=0 | 35.8 |
| `C06` 货架杯(侧把) | 2 / 0 / 0 | 2 / 0 / 0 | 0 / 0 / 0 / 0 | 7 / 7 / 0 / 0 | 3 / 3 / 1 \| Self=0, cuRobo=0 | 36.1 |
| `C07` 桌面杯(背把) | 2 / 0 / 0 | 2 / 0 / 0 | 4 / 0 / 0 / 0 | 9 / 5 / 1 / 0 | 6 / 5 / 1 \| Self=0, cuRobo=0 | 34.9 |
| `C08` 货架杯(背把) | 2 / 0 / 0 | 2 / 0 / 0 | 3 / 0 / 0 / 0 | 9 / 6 / 1 / 0 | 8 / 5 / 1 \| Self=0, cuRobo=0 | 39.9 |
| `C09` 货架视线邻物 | 18 / 16 / **7** (7) | 30 / 16 / **7** (7) | 18 / 1 / 1 / 0 | 23 / 1 / 1 / 0 | 26 / 2 / 1 \| **Self=1(1), cuRobo=1(1)** | 50.9 |
| **`C10` 货架通道邻物** | 0 / 0 / 0 | 18 / 0 / 0 | 6 / 3 / 2 / 0 | 12 / 5 / 3 / 0 | 9 / 2 / 1 \| **Self=1(1), cuRobo=1(1)** | 37.6 |

> **RM4D 过滤对 VGN 的影响单列**：在 `VGN50` 后叠加 `RM4D > 0.05`（`VGN_cal_th50_w80_rm4d`）仅过滤掉了本就在 `L2_ik` 无解的背向/陡顶候选，在 `C01 2v` 上保留了唯一可行解（`feas: 1 → 1`），**未造成任何额外漏解**，同时大幅减少了无效 IK 调用。

---

## 三、深度失败归因与 `025_mug` 专项分析

### 3.1 为什么原仓 VGN 在 `C01–C10` 仅得 `1/10`？（不是代码 Bug，而是 3D NMS 与分布失配）
1. **原生 NMS 峰值方向统计（全部 20 轮 84 个目标关联候选）**：
   - 货架背面接近（`|az| > 90°`）：**45 / 84（53.6%）**；
   - 陡俯视接近（`pitch < 35°`）：**23 / 84（27.4%）**；
   - 前向斜/侧抓（`pitch ≥ 35°, |az| ≤ 90°`）：仅 **16 / 84（19.0%）**。
2. **密集体素 `qual ≥ 0.50` 对比（2v）**：原网络在前向斜/侧抓方向其实给出了大量高分响应——`C01/C02` 各 **598 个**前向斜/侧体素、`C03/C04` **320–366 个**、`C05–C08` **212–394 个**、`C09/C10` **383–508 个**；但在 `select(max_filter_size=4)` 无方向 NMS 下被相邻背向/陡顶峰值压制。施加纯在线前向锥预掩膜后，盒体规划覆盖立即从 `1/6` 升至 **`6/6`（合并 1v/2v，含 `C10 2v`）**。
3. **补观差异（1v vs 2v）**：双视角在 `C01` 与 `C10` 上将物体前侧/顶面 TSDF 补全，救活了 `C01` 与 `C10`；但在 `C02 2v` 上，双视融合使前顶棱角处的峰值微调后撞到 Stage 2 目标早碰检查，暴露出 `max_filter_size=4` 单峰输出对微扰的脆弱性。

### 3.2 `025_mug` 专项：VGN 能否补上局部杯沿/把手抓法？
- **答案（当前预训练权重 + 冻结宽指下）**：**不能（在线规划通过 `0/4`）**。
- **精确量化归因**：
  - VGN 确实在 `025_mug` 的杯沿与把手外侧区域产生了高分检测（`C05–C08` 1v/2v 共 `43` 个目标关联候选，质量分 `0.58–0.92`），不再像解析 A/C 一样受“整体圆柱直径 `80.6 mm > 80 mm`”限制而完全空池；
  - 但由于 `7.5 mm` 粗体素与 `30 mm` TSDF 截断，VGN 对杯沿/杯壁预测的宽度集中在 **`39.8–60.0 mm`（中位 `52.4 mm`，`0/43` 小于 `35 mm`）**，远大于离线手选杯沿探针的 `22 mm`；
  - **Panda 薄指 vs 冻结宽指控制对照**（同一批 43 个候选）：在 Franka Panda 薄指（`18×10 mm`）模型下有 **`11/43`（25.6%）** 无碰且夹住杯体点云；切换至本平台冻结厚指（`32.0×31.9 mm`）后，**`35/43`（81.4%）** 被 Stage 2 `col:finger_early_hit_target` 拦截，即使将 `pregrasp_margin` 由 `22 mm` 压至 `10 mm` 仍仅 `6/43` 通过 Stage 2，全集仅 **`1/43`** 通过 `offline_v2`（`C07 2v vgn_0005`, `pitch=17.7°` 陡俯视，xArm6 舒适 IK 无解）；
  - 进一步放宽至密峰值（`th=0.30, nms=2, margin=10 mm`，生成 316–385 个目标候选），仅 `C05` 出现 2 个 cuRobo 可规划候选（`w=48.3–48.8 mm`），但均在精确网格 `offline_v2` 上失败（手指接近撞杯壁 `-2.2..-2.3 mm`）。
  - **结论**：要在本平台 `32×31.9 mm` 冻结夹爪上自主产出像第一批离线探针那样的 `025_mug` 局部杯沿抓法，仅靠 40³ 粗体素 + Panda 预训练的 VGN 不够，需要更高分辨率局部表面/点云抓取生成器（如 Contact-GraspNet / AnyGrasp 级局部点云模型或针对本平台夹爪尺寸重新生成数据微调）。

---

## 四、可复现命令

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
PY="$HOME/miniconda3/envs/env_curobo/bin/python"

# 1) 验证项目内 VGN 导入、权重 SHA256 与合成方盒原生推理 + 坐标对齐
PYTHONPATH="$PWD" "$PY" -Bu launch/experiments/exp05_vgn/verify_vgn_upstream_and_adapter.py

# 2) 在第一批 10 组 obs_replay_v1 (1v & 2v) 上运行 A / C / VGN 原仓对照
PYTHONPATH="$PWD" "$PY" -Bu launch/experiments/exp05_vgn/run_task2b_vgn_vs_ac_replay.py

# 3) 运行深度失败归因（Panda 薄指对照 + 密集体素方向分布 + VGN×cuRobo 诊断）
PYTHONPATH="$PWD/third_party/curobo:$PWD" "$PY" -Bu launch/experiments/exp05_vgn/diagnose_task2b_vgn_gaps.py

# 4) 运行纯在线前向工作空间锥 Pre-NMS 适配对照（Self vs cuRobo）
PYTHONPATH="$PWD/third_party/curobo:$PWD" "$PY" -Bu launch/experiments/exp05_vgn/test_vgn_front_hemi_adaptation.py
```

> 任务 2B 代表性 VGN 候选的真实 Isaac Sim PhysX 120 Hz 执行验收（揭示低平前视 TSDF 偏浅导致的实机夹空/倾倒现象）统一归档于任务 2C 联合验证报告中。

---

## 补充勘误（2026-12-21 第二批阶段性评审，保留原始记录不变）

1. **前向锥适配版本收益归因**：前向锥适配版本与原版在**目标关联区域范围及点数判定条件**上亦存在差异，因此不能将规划可行率提升的全部收益直接归因于 Pre-NMS 单一改动。
2. **物理失败归因边界**：后续任务 2C 的 6 次 VGN 物理失败受低平前视 TSDF 畸变、7.5 mm 体素分辨率、TCP 偏移转换、指长与闭合接触/偏心条件等多因素共同影响，不预设单一根因（多维定量诊断见第三批任务 3D.2 报告）。
