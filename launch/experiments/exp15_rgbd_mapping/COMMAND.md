# exp15_rgbd_mapping 可复现命令清单

本目录涵盖第一轮基线验证（15A 类别实例分割、15B 双后端三维 ESDF 与规划三层接入、15C 真实预测联通）及复核后补验（15D 接口修正与 15C 重算、15E 预测点云到实际预抓位与邻罐配对消融、15F 固定坐标动态建图更新）。所有命令均在离线已有数据上执行，不启动 Isaac Sim、不进行训练、不操作实机，单卡 RTX 2060 (6 GB) 须按顺序串行执行。

## 1. 环境分工（隔离不污染既有环境）

- **基础 Python**：模块注册与离线单测、15D 审计、15E-1 预测观测与 `offcenter_analytical`；
- **`env_vision_seg`**（独立隔离）：运行 15A（`yoloe-26s-seg.pt`, `yolo26s-seg.pt`）；
- **`env_edgegrasp`**（既有隔离）：运行 15E-2（EdgeGraspNet `ckpt-180` 在预测点云上全新推理）；
- **`env_curobo`**（既有隔离，未修改）：运行 15B-1/3、15C、15E-3a/3c/4、15F-1/3（本地 `third_party/curobo@78fd485`）；
- **`env_nvblox`**（独立隔离）：运行 15B-2、15E-3b、15F-2（`nvblox_torch 0.0.10`）。

## 2. 只读历史目录与全新时间戳输出目录（严禁覆写历史存档）

所有入口脚本已内置写保护守卫（拒绝写入 `20261223_141637_rgbd_mapping` 或含 `manifest.sha256` 的冻结目录）。每次新跑必须创建全新时间戳 `OUT_DIR`：

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
HIST_DIR=/home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp15_rgbd_mapping/20261223_141637_rgbd_mapping
OUT_DIR=/home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp15_rgbd_mapping/$(date +%Y%m%d_%H%M%S)_exp15_run
mkdir -p "$OUT_DIR"
```

## 3. 15D：离线单元测试与原 15C 分母重算（基础 Python）

```bash
python3 -B -m unittest \
  tests/integration/test_modular_registry_and_switching.py \
  tests/perception/test_exp15_segmenters_mappers_and_scene_cache.py -v

python3 -B launch/experiments/exp15_rgbd_mapping/run_15d_audit_and_fix_verify.py \
  --hist-dir "$HIST_DIR" \
  --out-dir "$OUT_DIR"
```

## 4. 15E：纯预测点云 -> 候选前筛 -> B1/B2 10mm 建图 -> xArm6 预抓位规划与邻罐消融

```bash
# 4.1 感知闸门、预测输入导出与 offcenter_analytical（基础 Python）
python3 -B launch/experiments/exp15_rgbd_mapping/run_15e_prepare_and_candidates.py \
  --in-15a-dir "$HIST_DIR/15a" \
  --out-dir "$OUT_DIR"

# 4.2 EdgeGraspNet ckpt-180 在预测点云上全新推理（env_edgegrasp，GPU）
PYTHONNOUSERSITE=1 /home/xiangchen/miniconda3/envs/env_edgegrasp/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15e_edgegrasp_infer.py \
  --out-dir "$OUT_DIR" --seed 42

# 4.3 冻结统一候选清单 + B1 10mm ESDF 建图（env_curobo，GPU）
/home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15e_build_maps_b1.py \
  --in-15a-dir "$HIST_DIR/15a" \
  --out-dir "$OUT_DIR"

# 4.4 B2 10mm ESDF 建图（env_nvblox，GPU）
LD_LIBRARY_PATH=/home/xiangchen/miniconda3/envs/env_nvblox/lib:${LD_LIBRARY_PATH:-} \
PYTHONNOUSERSITE=1 /home/xiangchen/miniconda3/envs/env_nvblox/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15e_build_maps_b2.py \
  --in-15a-dir "$HIST_DIR/15a" \
  --out-dir "$OUT_DIR"

# 4.5 同一 xArm6 cuRobo V2 规划器预抓位对照 + occ_bottle 邻罐消融 + C10 负例探针（env_curobo，GPU）
/home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15e_plan_and_ablate.py \
  --out-dir "$OUT_DIR" --seed 42 --max-attempts 2
```

## 5. 15F：固定相机与固定网格动态障碍更新（B1 vs B2）

```bash
# 5.1 B1 连续动态更新 + 末帧参照（env_curobo，GPU）
/home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15f_dynamic_b1.py \
  --out-dir "$OUT_DIR"

# 5.2 B2 连续动态更新 + 末帧参照（env_nvblox，GPU）
LD_LIBRARY_PATH=/home/xiangchen/miniconda3/envs/env_nvblox/lib:${LD_LIBRARY_PATH:-} \
PYTHONNOUSERSITE=1 /home/xiangchen/miniconda3/envs/env_nvblox/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15f_dynamic_b2.py \
  --out-dir "$OUT_DIR"

# 5.3 规划器同位置自动/强制刷新与球查询核验（env_curobo，GPU）
/home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15f_planner_verify.py \
  --out-dir "$OUT_DIR"
```

## 6. 15G / 15H / 15I：观察限位审计与斜视备选、统一感知绑定与插值动态语义补验

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
HIST_15A_DIR=/home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp15_rgbd_mapping/20261223_141637_rgbd_mapping/15a
HIST_15DEF_DIR=/home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp15_rgbd_mapping/20261224_073218_exp15def_offline_verify
OUT_DIR=/home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp15_rgbd_mapping/$(date +%Y%m%d_%H%M%S)_exp15ghi_run
mkdir -p "$OUT_DIR"

# 6.1 15H：统一逐帧感知校验、跨进程绑定与全套正负例（含 -O 禁用 assert 核验，基础 Python）
python3 -O -B launch/experiments/exp15_rgbd_mapping/run_15h_unified_input_verify.py \
  --in-15a-dir "$HIST_15A_DIR" --out-dir "$OUT_DIR"

# 6.2 15I-1&2：CPU 边界插值修复、cuRobo GPU 默认/保守碰撞实测与旧 0034 轨迹球心复算（env_curobo，GPU）
/home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15i_interp_and_gpu_probe.py \
  --hist-15def-dir "$HIST_15DEF_DIR" --out-dir "$OUT_DIR"

# 6.3 15I-3：15F 三层动态语义（历史 vs 当前辅助掩膜、后端距离场、规划器碰撞）
/home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15f_dynamic_b1.py --out-dir "$OUT_DIR"

LD_LIBRARY_PATH=/home/xiangchen/miniconda3/envs/env_nvblox/lib:${LD_LIBRARY_PATH:-} \
PYTHONNOUSERSITE=1 /home/xiangchen/miniconda3/envs/env_nvblox/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15f_dynamic_b2.py --out-dir "$OUT_DIR"

/home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15f_planner_verify.py --out-dir "$OUT_DIR"

# 6.4 15G-1&2：全链路观察限位审计与实验侧左右斜视舒适备选研究（基础 Python）
python3 -B launch/experiments/exp15_rgbd_mapping/run_15g_limits_and_oblique_study.py \
  --out-dir "$OUT_DIR"

# 6.5 15G-3：C06 SV_front_mid 单视合法起点独立端到端验证（零左斜视混入，15H 跨进程绑定）
python3 -B launch/experiments/exp15_rgbd_mapping/run_15g_c06_front_mid_prepare.py \
  --in-15a-dir "$HIST_15A_DIR" --out-dir "$OUT_DIR"

PYTHONNOUSERSITE=1 /home/xiangchen/miniconda3/envs/env_edgegrasp/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15e_edgegrasp_infer.py \
  --out-dir "$OUT_DIR" --subdir 15g/c06_front_mid_1view --seed 42

/home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15g_c06_maps_and_plan.py \
  --mode b1_map --in-15a-dir "$HIST_15A_DIR" --out-dir "$OUT_DIR"

LD_LIBRARY_PATH=/home/xiangchen/miniconda3/envs/env_nvblox/lib:${LD_LIBRARY_PATH:-} \
PYTHONNOUSERSITE=1 /home/xiangchen/miniconda3/envs/env_nvblox/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15g_c06_maps_and_plan.py \
  --mode b2_map --in-15a-dir "$HIST_15A_DIR" --out-dir "$OUT_DIR"

/home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15g_c06_maps_and_plan.py \
  --mode plan --out-dir "$OUT_DIR" --seed 42 --max-attempts 2

# 6.6 全部 26 项离线单元测试（-O 禁用 assert 模式，基础 Python）
python3 -O -B -m unittest \
  tests/integration/test_modular_registry_and_switching.py \
  tests/perception/test_exp15_segmenters_mappers_and_scene_cache.py -v
```

## 7. （可选）全量复跑原 15A / 15B / 15C 至新目录

```bash
# 15A（env_vision_seg）
cd /home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp15_rgbd_mapping/weights
PYTHONNOUSERSITE=1 /home/xiangchen/miniconda3/envs/env_vision_seg/bin/python -B \
  /home/xiangchen/isaac/projects/mobile_manipulator/launch/experiments/exp15_rgbd_mapping/run_15a_segmentation.py \
  --out-dir "$OUT_DIR"

# 15B-1/2/3 与 15C（读写分离）
cd /home/xiangchen/isaac/projects/mobile_manipulator
/home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15b_curobo_mapper.py \
  --out-dir "$OUT_DIR" --tsdf-voxel-size 0.005 --voxel-size 0.010 --truncation-distance 0.030

LD_LIBRARY_PATH=/home/xiangchen/miniconda3/envs/env_nvblox/lib:${LD_LIBRARY_PATH:-} \
PYTHONNOUSERSITE=1 /home/xiangchen/miniconda3/envs/env_nvblox/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15b_nvblox_mapper.py \
  --out-dir "$OUT_DIR" --voxel-size 0.010

/home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15b_planner_verify.py \
  --in-15b-dir "$OUT_DIR/15b" --out-dir "$OUT_DIR"

/home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp15_rgbd_mapping/run_15c_perception_mapping_bridge.py \
  --in-15a-dir "$HIST_DIR/15a" --out-dir "$OUT_DIR"
```

## 8. 校验清单与文档合规检查

```bash
# 核验历史 228 项原始证据未受影响
cd "$HIST_DIR" && sha256sum -c manifest.sha256

# 核验本次新运行目录证据清单（以实际运行目录为准）
cd /home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp15_rgbd_mapping/20261224_073218_exp15def_offline_verify && sha256sum -c manifest.sha256

# 文档与链接检查
cd /home/xiangchen/isaac/projects/mobile_manipulator && python3 -B tools/manage_docs.py check
```
