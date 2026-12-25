# exp21A 执行前离线准备（纯 CPU 内存反馈，零 Isaac / 零 GPU / 零真实下发）— 复现命令

本目录全部代码仅在实验侧 `launch/experiments/exp21_offline_exec_prep/` 下运行，不修改公共核心源码、冻结执行器、控制保护、碰撞资产与历史归档。

- 正式冻结归档：`generated/experiments/exp21_offline_exec_prep/20261224_193500_exp21a_offline_prep/`
- 依赖前置冻结目录：`generated/experiments/exp20_full_grasp_chain/20261224_192500_exp20d_recheck/`（`manifest.sha256` 必须校验通过）
- 如需复跑，必须指定全新时间戳 `--out-dir`（内置防覆写拒绝）。

## 1. 纯 CPU 定向验收测试（零 Isaac、零真实下发）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B -m unittest -v tests/perception/test_exp21a_offline_exec_prep.py
```

## 2. 运行 exp21A 完整离线准备与 17 项场景验收

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
OUT_DIR="generated/experiments/exp21_offline_exec_prep/$(date +%Y%m%d_%H%M%S)_exp21a_rerun"
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B launch/experiments/exp21_offline_exec_prep/run_exp21a_offline_prep.py \
  --exp20d-dir generated/experiments/exp20_full_grasp_chain/20261224_192500_exp20d_recheck \
  --out-dir "$OUT_DIR"
```

## 3. 只读归档清单与文档检查

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
(cd generated/experiments/exp21_offline_exec_prep/20261224_193500_exp21a_offline_prep && sha256sum -c --quiet manifest.sha256)
python3 -B tools/manage_docs.py check
```

---

# exp21B 执行一致性修复、公共控制时长简化与 B2 残余体素归因 — 复现命令

本轮严格保留上述 `exp21A` 基线脚本、单测与冻结归档不变，全部新增能力位于实验侧 `exp21b1_verified_executor.py`、`exp21b2_public_ctrl_and_simplify.py`、`exp21b3_voxel_attribution_and_gpu_worker.py` 与 `run_exp21b_pipeline.py`。

- 正式冻结归档：`generated/experiments/exp21_offline_exec_prep/20261224_200000_exp21b_exec_and_map/`
- 全程零 Isaac Sim、零真实控制下发、零公共源码改动；GPU 仅使用单次 `<= 8` 图的隔离 `env_nvblox` 对照批次。

## 4. 纯 CPU 全套单元测试（`exp20` + `exp21A` + `exp21B`）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B -m unittest -v \
    tests/perception/test_exp20_full_grasp_chain.py \
    tests/perception/test_exp21a_offline_exec_prep.py \
    tests/perception/test_exp21b_exec_and_map.py
```

## 5. 分阶段复跑 exp21B（须指定全新时间戳目录）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
OUT_DIR="generated/experiments/exp21_offline_exec_prep/$(date +%Y%m%d_%H%M%S)_exp21b_rerun"

# 阶段一（纯 CPU）：21B1 16 项反例与真实计划门控 + 21B2 公共控制语义与简化重核 + 21B3 CPU 归因
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B launch/experiments/exp21_offline_exec_prep/run_exp21b_pipeline.py \
  --stage cpu_b1_b2_b3_prep --out-dir "$OUT_DIR"

# 阶段二（单次隔离 env_nvblox GPU 8 图对照，<= 8 张图预算）
LD_LIBRARY_PATH=/home/xiangchen/miniconda3/envs/env_nvblox/lib \
  OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 \
  PYTHONPATH=/home/xiangchen/isaac/projects/mobile_manipulator \
  /home/xiangchen/miniconda3/envs/env_nvblox/bin/python -B \
  launch/experiments/exp21_offline_exec_prep/exp21b3_voxel_attribution_and_gpu_worker.py \
  --out-dir "$OUT_DIR"

# 阶段三（纯 CPU）：8 图微抬重核、汇总绘图与冻结 manifest.sha256
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B launch/experiments/exp21_offline_exec_prep/run_exp21b_pipeline.py \
  --stage finalize_after_gpu --out-dir "$OUT_DIR"
```

## 6. 只读归档清单校验

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
(cd generated/experiments/exp21_offline_exec_prep/20261224_200000_exp21b_exec_and_map && sha256sum -c --quiet manifest.sha256)
```

---

# exp21C 平行夹爪公共接口执行、全量 120 Hz 简化重核与融合顺序影响（纯 CPU 收尾）— 复现命令

本轮完全保留上述 `exp21A` 与 `exp21B` 全部脚本、单测与冻结归档不变，全程纯 CPU 离线（零 Isaac、零 GPU、零公共源码改动、零旧报告改动）。

- 正式冻结归档：`generated/experiments/exp21_offline_exec_prep/20261224_203500_exp21c_public_exec_and_verify/`

## 7. 纯 CPU 定向单元测试（`exp20` + `exp21A` + `exp21B` + `exp21C`）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B -m unittest -v \
    tests/perception/test_exp20_full_grasp_chain.py \
    tests/perception/test_exp21a_offline_exec_prep.py \
    tests/perception/test_exp21b_exec_and_map.py \
    tests/perception/test_exp21c_public_exec_and_verify.py
```

## 8. 一键复跑 exp21C 全套验证（须指定全新时间戳目录）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
OUT_DIR="generated/experiments/exp21_offline_exec_prep/$(date +%Y%m%d_%H%M%S)_exp21c_rerun"
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B launch/experiments/exp21_offline_exec_prep/run_exp21c_pipeline.py \
  --out-dir "$OUT_DIR"
```

## 9. 只读归档清单校验

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
(cd generated/experiments/exp21_offline_exec_prep/20261224_203500_exp21c_public_exec_and_verify && sha256sum -c --quiet manifest.sha256)
```

---

# exp21D 真实运行时适配、统一编译核验与单幕入口 CPU 干跑 — 复现命令

本轮完全保留上述 `exp21A`、`exp21B` 与 `exp21C` 全部脚本、单测与冻结归档不变，全程纯 CPU 离线（零 Isaac、零 GPU、零真实下发、零公共源码与旧报告改动、零 Git 写操作）。

- 正式冻结归档：`generated/experiments/exp21_offline_exec_prep/20261224_220000_exp21d_runtime_and_entry/`（改前快照位于 `generated/experiments/exp21_offline_exec_prep/20261224_211500_exp21d_runtime_and_entry/pre_edit_snapshot/`）

## 10. 纯 CPU 全套单元测试（`exp20` + `exp21A` + `exp21B` + `exp21C` + `exp21D`）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B -m unittest -v \
    tests/perception/test_exp20_full_grasp_chain.py \
    tests/perception/test_exp21a_offline_exec_prep.py \
    tests/perception/test_exp21b_exec_and_map.py \
    tests/perception/test_exp21c_public_exec_and_verify.py \
    tests/perception/test_exp21d_runtime_and_entry.py
```

## 11. 一键复跑 exp21D 完整纯 CPU 管线（须指定全新时间戳目录）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
OUT_DIR="generated/experiments/exp21_offline_exec_prep/$(date +%Y%m%d_%H%M%S)_exp21d_rerun"
PYTHONPATH=. MPLCONFIGDIR=/tmp/mpl_exp21d OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B launch/experiments/exp21_offline_exec_prep/run_exp21d_pipeline.py \
  --out-dir "$OUT_DIR"
```

## 12. 只读归档清单与文档检查

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
(cd generated/experiments/exp21_offline_exec_prep/20261224_220000_exp21d_runtime_and_entry && sha256sum -c --quiet manifest.sha256)
python3 -B tools/manage_docs.py check
```

---

# exp21E 真实离线后端联通、同幕全链绑定与收口边界验收 — 复现命令

本轮完全保留 `exp21A`–`21D` 全部既有脚本、单测与历史归档不变，零 Isaac、零真实控制下发、零公共源码改动。

- 正式冻结归档：`generated/experiments/exp21_offline_exec_prep/20261225_133000_exp21e_real_backend_closeout/`（改前快照位于 `generated/experiments/exp21_offline_exec_prep/20261224_222500_exp21e_real_backend_closeout/pre_edit_snapshot/`）

## 13. 纯 CPU 定向预检与全套回归（`exp20` + `exp21A`–`21E`，31 项）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
PYTHONPATH=. MPLCONFIGDIR=/tmp/mpl_exp21e OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B -m unittest -v \
    tests/perception/test_exp21d_runtime_and_entry.py \
    tests/perception/test_exp21e_real_backend_closeout.py
```

## 14. 串行复跑真实 `O→F1` 离线后端（须指定全新时间戳目录）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
OUT_DIR="generated/experiments/exp21_offline_exec_prep/$(date +%Y%m%d_%H%M%S)_exp21e_rerun"

# S1 & E1（纯 CPU）
PYTHONPATH=. MPLCONFIGDIR=/tmp/mpl_exp21e OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B launch/experiments/exp21_offline_exec_prep/exp21e2_real_backend_pipeline.py \
  --stage cpu_e1_and_s1 --out-dir "$OUT_DIR"

# S2-GPU（env_vision_seg）-> S2-Prepare（纯 CPU）
/home/xiangchen/miniconda3/envs/env_vision_seg/bin/python -B \
  launch/experiments/exp21_offline_exec_prep/worker_21e_gpu_stages.py --stage seg --run-dir "$OUT_DIR"
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B launch/experiments/exp21_offline_exec_prep/exp21e2_real_backend_pipeline.py \
  --stage cpu_s2_prepare --out-dir "$OUT_DIR"

# S3-GPU（env_nvblox）-> S4-GPU（env_edgegrasp）-> S5-GPU（env_curobo）
LD_LIBRARY_PATH=/home/xiangchen/miniconda3/envs/env_nvblox/lib OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 \
  PYTHONPATH=/home/xiangchen/isaac/projects/mobile_manipulator \
  /home/xiangchen/miniconda3/envs/env_nvblox/bin/python -B \
  launch/experiments/exp21_offline_exec_prep/worker_21e_gpu_stages.py --stage map_b2 --run-dir "$OUT_DIR"
OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONPATH=/home/xiangchen/isaac/projects/mobile_manipulator \
  /home/xiangchen/miniconda3/envs/env_edgegrasp/bin/python -B \
  launch/experiments/exp21_offline_exec_prep/worker_21e_gpu_stages.py --stage edgegrasp --run-dir "$OUT_DIR" --seed 42
OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=0 \
  PYTHONPATH=/home/xiangchen/isaac/projects/mobile_manipulator/third_party/curobo:/home/xiangchen/isaac/projects/mobile_manipulator \
  /home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp21_offline_exec_prep/worker_21e_gpu_stages.py --stage plan_full --run-dir "$OUT_DIR" --seed 42 --max-free-attempts 2

# S6–S8 全量 120 Hz 核验、E2-3 冲突反投影与 E3 封存（纯 CPU）
PYTHONPATH=. MPLCONFIGDIR=/tmp/mpl_exp21e OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B launch/experiments/exp21_offline_exec_prep/exp21e2_real_backend_pipeline.py \
  --stage cpu_e2_finalize --out-dir "$OUT_DIR"
```

## 15. 只读归档清单与文档检查

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
(cd generated/experiments/exp21_offline_exec_prep/20261225_133000_exp21e_real_backend_closeout && sha256sum -c --quiet manifest.sha256)
python3 -B tools/manage_docs.py check
```
