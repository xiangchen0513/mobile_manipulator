# exp20 预测感知下的 C06 货架完整抓取规划与离线独立核验 — 复现命令

本目录全部脚本位于 `launch/experiments/exp20_full_grasp_chain/`，不修改公共核心源码、控制器、执行器、碰撞资产及任何历史冻结归档。

- 正式冻结归档：`generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain/`
- 禁止覆盖已有非空归档目录（脚本内置拒绝逻辑）；如需复跑，**必须指定全新时间戳 `--out-dir`**。
- 全程离线，`Isaac Sim` 启动预算为 `0`，始终输出 `eligible_for_physical_submission = false`、`physical_executed = null`、`physical_success = null`。

## 1. 纯 CPU 定向反例与接口单元测试（推荐先跑）

验证错误前沿（`0.80 m`）、错误模式（`shelf_horizontal` 拒绝且不回退 `vertical`）、错图哈希/错坐标系、非法翻转、断段、遗漏 `shelf_extract`、未裁剪持物穿底板、以及合成避障中间点被 `to_trajectory_plan_compatible()` 丢失后从无碰反转为硬碰撞：

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
python3 -O -B -m unittest -v tests/perception/test_exp20_full_grasp_chain.py
```

## 2. 阶段 20A：纯 CPU 输入绑定、货架参数勘误与抓姿对账

绑定冻结的 `exp18` 第四轮目录 `generated/experiments/exp18_sync_observation/20261224_154500_exp18_r4_complete/`（仅 `O` / `F1`，排除 `F0` 与仿真真值），核对 `exp04_rack35_mixed` 与 37 静态盒，生成输入差异清单并复建 `GraspPose6D`：

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
OUT_DIR="generated/experiments/exp20_full_grasp_chain/$(date +%Y%m%d_%H%M%S)_exp20_rerun"
python3 -B launch/experiments/exp20_full_grasp_chain/run_exp20_full_chain.py \
  --stage 20a_prepare \
  --out-dir "$OUT_DIR"
```

## 3. 阶段 20B：单次小规模离线 GPU 完整抓取规划（`env_curobo`）

> 执行前必须核实宿主机无 `Isaac Sim` 占用且 GPU 可用显存充足；严格限制总调用 `<= 8` 个候选（单视 4 + 双视 4），`seed=42`，`max_free_attempts=2`，锁定原 `selected_flip_180`，强制开启闭合扫掠与持物检查。
> 注意：`env_curobo` 中 `setuptools_scm` 需要访问用户级 `tomli`，需通过 `env -u PYTHONNOUSERSITE` 启动。

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
env -u PYTHONNOUSERSITE /home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp20_full_grasp_chain/worker_20b_curobo_full_plan.py \
  --out-dir "$OUT_DIR" \
  --max-candidates 8 \
  2>&1 | tee "$OUT_DIR/logs/20b_curobo_full_plan.log"
```

## 4. 阶段 20C：纯 CPU 独立几何与感知安全核验、执行路径对照、可视化与清单封存

基于 `20a/` 与 `20b/` 产物，执行 7 段独立未裁剪 OBB + 固定底盘 6 形状分离检查 + 同源 B2 ESDF (`require_sensor_evidence`) 审计、`execute_grasp_6dof` 实际下发折线对比与独立重核验、X–Z 侧视与 8×7 阶段矩阵绘图，并写入 `input_manifest.json`、`output_manifest.json`、`manifest.sha256`：

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
python3 -B launch/experiments/exp20_full_grasp_chain/run_exp20_full_chain.py \
  --stage 20c_finalize \
  --out-dir "$OUT_DIR"
```

（若已确认宿主机环境就绪，也可用 `--stage all --out-dir "$OUT_DIR"` 串联 20A → 20B → 20C。）

## 5. 只读校验（冻结归档哈希与文档规范）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
(cd generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain && sha256sum -c --quiet manifest.sha256)
(cd generated/experiments/exp18_sync_observation/20261224_154500_exp18_r4_complete && sha256sum -c --quiet manifest.sha256)
python3 -B tools/manage_docs.py check
```

## 6. exp20D 纯 CPU 绑定修复重核、联合持物包络、失抓开度与 13 项反例补验

- 正式冻结归档：`generated/experiments/exp20_full_grasp_chain/20261224_192500_exp20d_recheck/`（含 `pre_edit_snapshot/` 改前快照）

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
OUT_20D="generated/experiments/exp20_full_grasp_chain/$(date +%Y%m%d_%H%M%S)_exp20d_rerun"
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B launch/experiments/exp20_full_grasp_chain/run_exp20d_recheck.py \
  --out-dir "$OUT_20D"

# 验证 Codex 原探测脚本（两项误判均须返回 INPUT_INVALID 且 independent_geom_ok=False）
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B generated/experiments/exp20_full_grasp_chain/20261224_191535_codex_review/probes.py

# 只读校验 exp20D 归档清单
(cd generated/experiments/exp20_full_grasp_chain/20261224_192500_exp20d_recheck && sha256sum -c --quiet manifest.sha256)
```
