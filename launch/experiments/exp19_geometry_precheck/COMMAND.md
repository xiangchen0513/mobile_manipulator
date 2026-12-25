# exp19_geometry_precheck 复现命令（纯 CPU 离线）

本目录包含 `exp19` 全机器人碰撞球几何精度（19A）、局部地图外安全证据（19B）、实验侧显式底盘静态补查及物理盒/插值域边缘带复算（19C），以及固定底盘外碰与机械臂自碰归因分离修正（19D）纯 CPU 离线脚本与定向测试。
- 严格只读冻结 URDF、USD 碰撞缓存、`exp17` 冻结 `17b`（主样本 B2 `C06 0038`）及 `exp19` 冻结归档 `20261224_144000_exp19_geometry_precheck`、`20261224_164000_exp19c_base_static_check`。
- 零 `exp18` 数据读取、零 `exp18` 脚本导入、零 Isaac Sim、零 GPU、零共享源码修改。
- 所有写盘命令默认自动创建全新时间戳目录，且脚本显式**拒绝覆盖已有非空归档目录**。
- 全程保持 `eligible_for_physical_submission = False`。

## 1. exp19A/19B 碰撞球几何精度与图外审计（自动新建时间戳目录，不覆盖冻结归档）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator && \
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" python3 -O -B \
  launch/experiments/exp19_geometry_precheck/run_exp19_geometry_precheck.py
```

## 2. exp19C 显式底盘静态补查、单调合并与 95 次边缘带复算（自动新建时间戳目录，拒绝覆盖）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator && \
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" python3 -O -B \
  launch/experiments/exp19_geometry_precheck/run_exp19c_base_static_check.py
```

## 3. exp19D 固定底盘外部碰撞与机械臂自碰归因分离与四格对照（自动新建时间戳目录，拒绝覆盖）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator && \
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" python3 -O -B \
  launch/experiments/exp19_geometry_precheck/run_exp19d_base_attribution_fix.py
```

## 4. 定向 CPU 回归测试（`-O -B`，覆盖 19A/19B、19C 与 19D 全部不变量与隔离性）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator && \
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" python3 -O -B -m unittest -v \
  launch/experiments/exp19_geometry_precheck/test_exp19_geometry_precheck.py \
  launch/experiments/exp19_geometry_precheck/test_exp19c_base_static_check.py \
  launch/experiments/exp19_geometry_precheck/test_exp19d_base_attribution_fix.py
```

## 5. 冻结归档只读 SHA-256 校验与文档规范检查

```bash
(cd /home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp19_geometry_precheck/20261224_144000_exp19_geometry_precheck && LC_ALL=C sha256sum -c --quiet manifest.sha256) && \
(cd /home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp19_geometry_precheck/20261224_164000_exp19c_base_static_check && LC_ALL=C sha256sum -c --quiet manifest.sha256) && \
(cd /home/xiangchen/isaac/projects/mobile_manipulator/generated/experiments/exp19_geometry_precheck/20261224_165848_exp19d_base_attribution_fix && LC_ALL=C sha256sum -c --quiet manifest.sha256) && \
cd /home/xiangchen/isaac/projects/mobile_manipulator && python3 -B tools/manage_docs.py check
```
