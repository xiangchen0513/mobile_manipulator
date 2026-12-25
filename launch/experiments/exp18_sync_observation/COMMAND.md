# exp18_sync_observation 复现命令

在仓库根目录 `/home/xiangchen/isaac/projects/mobile_manipulator` 下执行。所有离线核验在基础 CPU 环境执行，不混合 conda 环境；所有可写命令必须写入**全新时间戳目录**，严禁覆写已封存的首轮归档 `20261224_121000_exp18_sync_observation`、第二轮归档 `20261224_130000_exp18_resume`、第三轮归档 `20261224_135500_exp18_base_hold` 或第四轮归档 `20261224_154500_exp18_r4_complete`。

## 1. 全量 CPU 回归、第三轮命令 72 淘汰复现与第四轮真实命令表/底盘预检验收（`-O -B`）

```bash
# 1.1 第三轮真实日志命令 72 第 1184/1185 步淘汰旧/新行为复现（写入新临时文件）
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -O -B \
  launch/experiments/exp18_sync_observation/verify_18a_r4_command_eviction.py \
  --out /tmp/exp18_r4_cmd72_repro.json

# 1.2 第四轮/第三轮/第二轮 exp18 验收与全量 CPU 回归测试（-O -B）
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -O -B -m unittest \
  tests/perception/test_exp18_round4_wait_and_base_precheck.py \
  tests/perception/test_exp18_round3_hold_and_replay_audit.py \
  tests/perception/test_exp18_round2_regressions_and_smoke.py -v
```

> 说明：`test_exp18_round4_wait_and_base_precheck.py` 在 `-O` 优化模式下用生产 `InProcessCommands` + `ArmTargetState` + 120 Hz `electronic_hold` 跑通 >1000 步 4 臂段 + 3 帧采图 + `18C mock_stub`，验证成功回执一次性锁存、全故障/替换/票据/接触中止以及底盘 6 形状预检（建场 592.835 mm、C06 11 离散位姿最小 292.835 mm 与注入阻断）。

## 2. 新运行目录前置核验（18B 全场景 + 20 mm / 3° 偏移包络预检 + 18C 隔离 GPU 环境预检）

```bash
OUT_DIR=generated/experiments/exp18_sync_observation/$(date +%Y%m%d_%H%M%S)_exp18_run
mkdir -p "$OUT_DIR/18b" "$OUT_DIR/18c" "$OUT_DIR/viz"

# 2.1 18B 全场景（37 静态 + 20 动态 + 10 点 20 mm / 3° 偏移包络）离线预检
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -O -B \
  launch/experiments/exp18_sync_observation/precheck_18b_c06.py \
  --out "$OUT_DIR/18b/18b_full_scene_precheck.json"

# 2.2 18C 四套隔离 GPU conda 解释器与本地离线权重预检（缺项立即报错，绝不静默降级至 CPU）
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -O -B \
  launch/experiments/exp18_sync_observation/run_18c_single_vs_dual_replay.py \
  --out-dir "$OUT_DIR" --stage check_envs
```

## 3. 18B 单次授权无头纯观察 Isaac Sim 采集（可选启用已有电子驻车保持）

```bash
# 仅在通过上述前置核验且获得当轮单次仿真授权时，对全新目录 OUT_DIR 执行；
# --base-hold-mode 默认为 zero_velocity，传 electronic_hold 启用 compute_base_hold_velocity_body 原参数：
PYTHONNOUSERSITE=1 PYTHONPATH=. /home/xiangchen/miniconda3/envs/env_isaaclab/bin/python -B \
  launch/experiments/exp18_sync_observation/run_18b_sync_observe_c06_isaac.py \
  --out-dir "$OUT_DIR" \
  --base-hold-mode electronic_hold --settle-steps 45 --arm-speed-rad-s 0.50 \
  --headless --enable_cameras --device cpu --render-gpu 0 --rendering_mode performance
```

## 4. 18C 单视 [F1] vs 双视 [O, F1] 正式串行评估与两轮漂移图生成

```bash
# 在关闭 Isaac Sim 并确认显存释放后，对新运行目录 OUT_DIR 串行调度全部隔离环境阶段：
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl_exp18 python3 -O -B \
  launch/experiments/exp18_sync_observation/run_18c_single_vs_dual_replay.py \
  --out-dir "$OUT_DIR" --stage all --seed 42 --max-attempts 2

# 生成第二轮 vs 第三轮按阶段对齐底盘漂移图（只读消费两轮 JSONL，输出至可写路径）：
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl_exp18 python3 -O -B \
  launch/experiments/exp18_sync_observation/plot_r3_vs_r2_drift.py \
  --r3-dir generated/experiments/exp18_sync_observation/20261224_135500_exp18_base_hold \
  --out /tmp/exp18_r3_vs_r2_drift_replay.png
```

> 若新运行目录中不存在可信 `F1` 帧，入口会自动进入诚实阻断模式（写出 `18c/18c_single_vs_dual_report.json`，标记 `blocked_no_trusted_f1_frame`，绝不以 `F0`、历史帧或合成帧替代）。

## 5. 第二轮实采 F0/O 独立诊断复现（对新复制目录运行，避免改写冻结归档）

```bash
# 只读来源归档：generated/experiments/exp18_sync_observation/20261224_130000_exp18_resume
# 若需重跑 F0/O 仅实帧诊断（不执行规划），请先将 18b/ 只读复制到新目录 DIAG_OUT，再分阶段运行：
DIAG_OUT=/tmp/exp18_r2_diag_replay
mkdir -p "$DIAG_OUT" && cp -r generated/experiments/exp18_sync_observation/20261224_130000_exp18_resume/18b "$DIAG_OUT/"
PYTHONNOUSERSITE=1 PYTHONPATH=. /home/xiangchen/miniconda3/envs/env_vision_seg/bin/python -B \
  launch/experiments/exp18_sync_observation/diag_real_f0_o_frames.py --stage seg --out-dir "$DIAG_OUT"
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -O -B \
  launch/experiments/exp18_sync_observation/diag_real_f0_o_frames.py --stage prepare --out-dir "$DIAG_OUT"
LD_LIBRARY_PATH=/home/xiangchen/miniconda3/envs/env_nvblox/lib PYTHONNOUSERSITE=1 PYTHONPATH=. \
  /home/xiangchen/miniconda3/envs/env_nvblox/bin/python -B \
  launch/experiments/exp18_sync_observation/diag_real_f0_o_frames.py --stage map_b2 --out-dir "$DIAG_OUT"
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl_exp18_diag python3 -O -B \
  launch/experiments/exp18_sync_observation/diag_real_f0_o_frames.py --stage viz --out-dir "$DIAG_OUT"
```

## 6. exp18D 腕部相机观测盲区回投归因与夹爪开度变化离线核查（纯 CPU，零 GPU，拒绝覆盖）

```bash
# 只读第四轮冻结归档，自动新建时间戳目录并生成原始表、CSV、两张图与 manifest.sha256：
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" MPLCONFIGDIR=/tmp/mpl_exp18d python3 -O -B \
  launch/experiments/exp18_sync_observation/run_exp18d_blindspot_and_opening_audit.py

# 定向 CPU 验收测试（-O -B，验证零 exp19 与零仿真真值补图、防覆写与全部不变量）：
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" MPLCONFIGDIR=/tmp/mpl_exp18d python3 -O -B -m unittest -v \
  tests/perception/test_exp18d_blindspot_and_opening_audit.py
```

## 7. 文档合规与已封存归档只读校验

```bash
python3 -B tools/manage_docs.py check
(cd generated/experiments/exp18_sync_observation/20261224_121000_exp18_sync_observation && LC_ALL=C sha256sum -c --quiet manifest.sha256)
(cd generated/experiments/exp18_sync_observation/20261224_130000_exp18_resume && LC_ALL=C sha256sum -c --quiet manifest.sha256)
(cd generated/experiments/exp18_sync_observation/20261224_135500_exp18_base_hold && LC_ALL=C sha256sum -c --quiet manifest.sha256)
(cd generated/experiments/exp18_sync_observation/20261224_154500_exp18_r4_complete && LC_ALL=C sha256sum -c --quiet manifest.sha256)
(cd generated/experiments/exp18_sync_observation/20261224_170837_exp18d_blindspot_opening && LC_ALL=C sha256sum -c --quiet manifest.sha256)
```
