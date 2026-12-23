# `exp14_fixed_observation_base` 固定观测下原位搜索 vs 换站规划复现命令

> 纯 CPU 离线实验，不启动 Isaac Sim、训练、GPU 推理或实机；只读消费既有回放数据，不修改公共模块、核心算法、物理资产、根目录长期正文或历史清单；脚本拒绝覆盖已有非空输出目录。

## 1. 运行固定观测对照实验（含 C02/C08 口径校验 + C06/C10 四组主测）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
OUT_DIR="generated/experiments/exp14_fixed_observation_base/<YYYYMMDD_HHMMSS>_fixed_obs_base"
mkdir -p "$OUT_DIR"
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 -B \
  launch/experiments/exp14_fixed_observation_base/run_exp14_fixed_observation_base.py \
  --out-dir "$OUT_DIR" 2>&1 | tee "$OUT_DIR/run.log"
```

## 2. 校验本轮产物清单与文档导航

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
sha256sum --quiet -c generated/experiments/exp14_fixed_observation_base/20261222_181525_fixed_obs_base/manifest.sha256
python3 -B tools/manage_docs.py check
```
