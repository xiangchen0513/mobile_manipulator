# exp17_fresh_replan 复现命令

在仓库根目录 `/home/xiangchen/isaac/projects/mobile_manipulator` 下执行。所有隔离 GPU 阶段按顺序串行执行，不混合 conda 环境。

## 1. CPU 回归与定向单元测试（37 项，`-O -B` 模式）

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -O -B -m unittest \
  tests/integration/test_modular_registry_and_switching.py \
  tests/perception/test_exp15_segmenters_mappers_and_scene_cache.py \
  tests/perception/test_exp16_robot_filter_and_safety_verifier.py \
  tests/perception/test_exp17_credibility_provenance_and_sync_capture.py -v
```

## 2. 单命令全流程（17A + 17B 原始 RGB-D 全新重规划 + 17C 前置核验 + 可视化）

```bash
OUT_DIR=generated/experiments/exp17_fresh_replan/<YYYYMMDD_HHMMSS>_exp17_fresh_replan
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl_cache_exp17 \
  python3 -B launch/experiments/exp17_fresh_replan/run_exp17_fresh_replan.py \
  --out-dir "$OUT_DIR" --stage all --seed 42 --max-attempts 2
```

## 3. 分阶段独立重放命令

```bash
OUT_DIR=generated/experiments/exp17_fresh_replan/<YYYYMMDD_HHMMSS>_exp17_fresh_replan

# 3.1 17A 距离可信度审计与全部对照（基础 CPU）
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -B launch/experiments/exp17_fresh_replan/run_exp17_fresh_replan.py --out-dir "$OUT_DIR" --stage 17a

# 3.2 17A nvblox ±2.0m 截断上限与 TSDF 实测（env_nvblox）
LD_LIBRARY_PATH=/home/xiangchen/miniconda3/envs/env_nvblox/lib PYTHONNOUSERSITE=1 PYTHONPATH=. \
  /home/xiangchen/miniconda3/envs/env_nvblox/bin/python -B \
  launch/experiments/exp17_fresh_replan/worker_17b_stages.py --stage nvblox_cap_diag --out-dir "$OUT_DIR"

# 3.3 17B 全新 YOLOE / YOLO26 分割推理（env_vision_seg）
PYTHONNOUSERSITE=1 PYTHONPATH=. /home/xiangchen/miniconda3/envs/env_vision_seg/bin/python -B \
  launch/experiments/exp17_fresh_replan/worker_17b_stages.py --stage seg --out-dir "$OUT_DIR"

# 3.4 17B 本体过滤、v2 绑定、目标点云/代理与解析候选（基础 CPU）
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -B launch/experiments/exp17_fresh_replan/run_exp17_fresh_replan.py --out-dir "$OUT_DIR" --stage prepare

# 3.5 17B B2 nvblox 过滤建图（主链，env_nvblox）
LD_LIBRARY_PATH=/home/xiangchen/miniconda3/envs/env_nvblox/lib PYTHONNOUSERSITE=1 PYTHONPATH=. \
  /home/xiangchen/miniconda3/envs/env_nvblox/bin/python -B \
  launch/experiments/exp17_fresh_replan/worker_17b_stages.py --stage map_b2 --out-dir "$OUT_DIR"

# 3.6 17B B1 cuRobo 过滤建图（静态对照，env_curobo；勿设 PYTHONNOUSERSITE=1）
PYTHONPATH=.:third_party/curobo /home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp17_fresh_replan/worker_17b_stages.py --stage map_b1 --out-dir "$OUT_DIR"

# 3.7 17B EdgeGraspNet ckpt-180 新推理与前筛（env_edgegrasp）
PYTHONNOUSERSITE=1 PYTHONPATH=. /home/xiangchen/miniconda3/envs/env_edgegrasp/bin/python -B \
  launch/experiments/exp17_fresh_replan/worker_17b_stages.py --stage edgegrasp --out-dir "$OUT_DIR" --seed 42

# 3.8 17B cuRobo 预抓重规划（env_curobo）
PYTHONPATH=.:third_party/curobo /home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp17_fresh_replan/worker_17b_stages.py --stage plan --out-dir "$OUT_DIR" --seed 42 --max-attempts 2

# 3.9 17B 独立安全核验、新旧溯源区分与隔离事后评分（基础 CPU）
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -B launch/experiments/exp17_fresh_replan/run_exp17_fresh_replan.py --out-dir "$OUT_DIR" --stage verify

# 3.10 17C 无头纯观察仿真前置核验门控（基础 CPU，未满足合法初态前提时自动停止仿真分支）
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -B launch/experiments/exp17_fresh_replan/run_17c_sync_observe_c06_isaac.py --out-dir "$OUT_DIR" --precheck-only

# 3.11 C06 对比图生成（基础 CPU）
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl_cache_exp17 \
  python3 -B launch/experiments/exp17_fresh_replan/run_exp17_fresh_replan.py --out-dir "$OUT_DIR" --stage viz
```
