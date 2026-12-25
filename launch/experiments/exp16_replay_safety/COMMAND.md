# exp16_replay_safety 复现命令

本目录为 `exp16`（16A 机器人本体过滤、16B 预抓轨迹独立安全核验、16C 统一离线回放与可视化）的正式运行入口。所有历史 `exp15` 归档目录严格只读，新运行必须指定全新的 `--out-dir`。

## 1. 全量定向单测与历史回归（31 项，纯 CPU）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -O -B -m unittest \
  tests/integration/test_modular_registry_and_switching.py \
  tests/perception/test_exp15_segmenters_mappers_and_scene_cache.py \
  tests/perception/test_exp16_robot_filter_and_safety_verifier.py -v
```

## 2. 单一命令一键完成全部 16A / 16B / 16C（含串行 B2/B1 过滤建图、汇总表与两张可视化）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
OUT=generated/experiments/exp16_replay_safety/$(date +%Y%m%d_%H%M%S)_exp16_replay_safety
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -O -B \
  launch/experiments/exp16_replay_safety/run_exp16_replay_safety.py \
  --out-dir "$OUT" \
  --gpu-maps-mode rebuild
```

> 说明：
> - `--gpu-maps-mode rebuild` 会在单卡 GPU 上严格串行调用 `env_nvblox`（优先构建 B2 过滤图与 C01/C10 负例环境图）和 `env_curobo`（B1 静态对照）；若隔离环境不存在则明示依赖缺失并记录，绝不静默拿未过滤旧图冒充已过滤。
> - 若需纯 CPU 复算（不调用 GPU 建图），将参数改为 `--gpu-maps-mode skip`；若已在 `$OUT/16c/maps/` 下建好过滤图，使用 `--gpu-maps-mode use_existing`。

## 3. 单独复跑 B2 / B1 隔离 GPU 过滤建图（可选分步复现）

```bash
# B2 nvblox_torch（优先，需 LD_LIBRARY_PATH 指向 env_nvblox/lib）
LD_LIBRARY_PATH=/home/xiangchen/miniconda3/envs/env_nvblox/lib \
PYTHONNOUSERSITE=1 \
PYTHONPATH=/home/xiangchen/isaac/projects/mobile_manipulator \
/home/xiangchen/miniconda3/envs/env_nvblox/bin/python -B \
  launch/experiments/exp16_replay_safety/run_16c_build_filtered_maps.py \
  --backend b2_nvblox --out-dir "$OUT"

# B1 cuRobo V2 Mapper（静态对照）
PYTHONPATH=/home/xiangchen/isaac/projects/mobile_manipulator:/home/xiangchen/isaac/projects/mobile_manipulator/third_party/curobo \
/home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp16_replay_safety/run_16c_build_filtered_maps.py \
  --backend b1_curobo --out-dir "$OUT"
```

## 4. 文档链接与清单校验

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
python3 -B tools/manage_docs.py check
(cd generated/experiments/exp16_replay_safety/20261224_102800_exp16_replay_safety && sha256sum -c manifest.sha256 --quiet && echo "exp16 manifest OK")
```
