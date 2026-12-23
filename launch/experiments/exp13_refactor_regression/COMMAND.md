# `exp13_refactor_regression` 重构回归、观测与抓姿一致性及执行偏差复核命令

> 所有脚本均只读消费既有回放与历史存档，不修改 `CarNav`、`third_party/`、原始观测数据集、历史清单或冻结物理基线；重跑时请指定全新的输出目录（脚本拒绝覆盖已有结果）。

---

## 1. 推荐日常小样本回归命令（仓库内或仓库外 CWD 均可运行，纯 CPU）

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=/home/xiangchen/isaac/projects/mobile_manipulator \
python3 -B -m unittest \
  tests.integration.test_exp13_input_consistency_and_regression \
  tests.integration.test_exp13_offline_contact_audit \
  tests.integration.test_modular_registry_and_switching \
  tests.grasping.test_exp13_candidate_store_and_multibase \
  tests.perception.test_unified_local_env_and_candidate_store \
  tests.perception.test_exp12_real_audit_and_metrology \
  tests.integration.test_exp12_arm_feedback_check \
  tests.perception.test_real_io_replay -v
```

---

## 2. 13A：输入错配复核与历史批次只读影响审计（基础 Python）

```bash
# 复核 Codex 4 类输入错配反例均已报错拦截、3 类合法输入保持正常
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -B \
  generated/experiments/exp13_refactor_regression/20261222_145921_codex_input_0TcJ19/probe.py

# 只读审计 exp06–exp11 全部 6 批次 / 81 脚本
OPENBLAS_NUM_THREADS=1 python3 -B \
  launch/experiments/exp13_refactor_regression/run_13a_history_audit.py \
  --out generated/experiments/exp13_refactor_regression/<run_tag>/13a_history_audit.json
```

---

## 3. 13B：端到端传递、同进程隔离、真实 GPU 网络配对与双规划器同题对比

```bash
# 3.1 CPU 端到端传递、同进程状态隔离、在线/真值钩子隔离
OPENBLAS_NUM_THREADS=1 python3 -B \
  launch/experiments/exp13_refactor_regression/run_13b_cpu_combos_and_isolation.py \
  --out generated/experiments/exp13_refactor_regression/<run_tag>/13b_cpu_combos_and_isolation.json

# 3.2 EdgeGraspNet-std 真实 GPU 前向全字段配对（env_edgegrasp，串行）
PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 /home/xiangchen/miniconda3/envs/env_edgegrasp/bin/python -B \
  launch/experiments/exp13_refactor_regression/run_13b_gpu_networks_and_curobo.py \
  --mode edgegrasp \
  --out generated/experiments/exp13_refactor_regression/<run_tag>/13b_edgegrasp_std_full_paired.json

PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 /home/xiangchen/miniconda3/envs/env_edgegrasp/bin/python -B \
  launch/experiments/exp11_module_check/verify_modular_equivalence.py \
  --stage edgegrasp --out-dir generated/experiments/exp13_refactor_regression/<run_tag>/exp11_verify_rerun

# 3.3 GraspGen-X Diffusion 真实 GPU 前向全字段配对（env_graspgenx，串行）
PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 /home/xiangchen/miniconda3/envs/env_graspgenx/bin/python -B \
  launch/experiments/exp13_refactor_regression/run_13b_gpu_networks_and_curobo.py \
  --mode graspgenx \
  --out generated/experiments/exp13_refactor_regression/<run_tag>/13b_graspgenx_diff_full_paired.json

PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 /home/xiangchen/miniconda3/envs/env_graspgenx/bin/python -B \
  launch/experiments/exp11_module_check/verify_modular_equivalence.py \
  --stage graspgenx --out-dir generated/experiments/exp13_refactor_regression/<run_tag>/exp11_verify_rerun

# 3.4 cuRobo 全模块配对 + 双规划器同题（C02/C08/C10）分段连续性与 OBB 审计（env_curobo，串行）
PYTHONPATH=$PWD/third_party/curobo:$PWD OPENBLAS_NUM_THREADS=1 /home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp11_module_check/verify_modular_equivalence.py \
  --stage curobo --out-dir generated/experiments/exp13_refactor_regression/<run_tag>/exp11_verify_rerun

PYTHONPATH=$PWD/third_party/curobo:$PWD OPENBLAS_NUM_THREADS=1 /home/xiangchen/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp13_refactor_regression/run_13b_gpu_networks_and_curobo.py \
  --mode curobo_planner_compare \
  --out generated/experiments/exp13_refactor_regression/<run_tag>/13b_two_planners_compare.json
```

---

## 4. 13C：多站位观测融合一致性与候选库压测（基础 Python）

```bash
OPENBLAS_NUM_THREADS=1 python3 -B \
  launch/experiments/exp13_refactor_regression/run_13c_multibase_and_store.py \
  --out-dir generated/experiments/exp13_refactor_regression/<run_tag>
```

---

## 5. 13D：离线 USD 核查与单实例无头 Isaac Sim 有限冒烟

```bash
# 5.1 离线 USD 单测（11/11）与资产静态审计（不启动 Isaac App）
USD_EXT=/home/xiangchen/miniconda3/envs/env_isaaclab/lib/python3.10/site-packages/isaacsim/extscache/omni.usd.libs-1.0.1+d02c707b.lx64.r.cp310
PYTHONPATH=$PWD:$USD_EXT LD_LIBRARY_PATH=$USD_EXT/bin OPENBLAS_NUM_THREADS=1 \
  /home/xiangchen/miniconda3/envs/env_isaaclab/bin/python -B -m unittest \
  tests.foundation.test_parallel_gripper tests.foundation.test_wheel_visuals -v

PYTHONPATH=$PWD:$USD_EXT LD_LIBRARY_PATH=$USD_EXT/bin OPENBLAS_NUM_THREADS=1 \
  /home/xiangchen/miniconda3/envs/env_isaaclab/bin/python -B \
  launch/experiments/exp13_refactor_regression/run_13d_usd_static_audit.py \
  --out generated/experiments/exp13_refactor_regression/<run_tag>/13d_usd_offline_audit.json

# 5.2 单实例无头 Isaac 有限冒烟（开放桌面 -> 同实例切场 -> 货架 C02 公共 execute_grasp_6dof；RTX 2060 须用 --device cpu）
PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 /home/xiangchen/miniconda3/envs/env_isaaclab/bin/python -B \
  launch/experiments/exp13_refactor_regression/run_13d_isaac_smoke.py \
  --headless --enable_cameras --device cpu --render-gpu 0 --rendering_mode performance \
  --out-dir generated/experiments/exp13_refactor_regression/<run_tag>/13d_isaac_smoke
```

---

## 6. 13E & 13F：控制反例/持物模型离线复核、暖启动分支覆盖与仓外 CWD CLI 检查

```bash
OPENBLAS_NUM_THREADS=1 python3 -B \
  launch/experiments/exp13_refactor_regression/run_13e_offline_control_and_held_audit.py \
  --out generated/experiments/exp13_refactor_regression/<run_tag>/13e_control_and_held_audit.json

OPENBLAS_NUM_THREADS=1 python3 -B \
  launch/experiments/exp13_refactor_regression/run_13f_branch_warmstart_and_cwd.py \
  --out generated/experiments/exp13_refactor_regression/<run_tag>/13f_warmstart_and_cwd.json
```

---

## 7. 离线证据勘误与补强验证（2026-12-22 补强轮，纯 CPU，零 Isaac）

```bash
# 7.1 13B/C：抓姿前筛 9 阶段逐候选明细、C06 单列诊断表与候选库身份隔离审计
OPENBLAS_NUM_THREADS=1 python3 -B \
  launch/experiments/exp13_refactor_regression/run_13bc_gating_and_store_audit.py \
  --out generated/experiments/exp13_refactor_regression/<new_errata_tag>/13bc_gating_and_store_audit.json

# 7.2 13D：纯离线接触审计器 10 组真实格式合成测试与历史 3 次冒烟证据边界审计
OPENBLAS_NUM_THREADS=1 python3 -B \
  launch/experiments/exp13_refactor_regression/run_13d_offline_contact_audit.py \
  --out generated/experiments/exp13_refactor_regression/<new_errata_tag>/13d_offline_contact_audit.json

# 7.3 13A/13F：动态历史影响审计（含注入灵敏度验证）与仓外 CLI 修正复跑
OPENBLAS_NUM_THREADS=1 python3 -B \
  launch/experiments/exp13_refactor_regression/run_13a_history_audit.py \
  --out generated/experiments/exp13_refactor_regression/<new_errata_tag>/13a_history_audit_v2.json

OPENBLAS_NUM_THREADS=1 python3 -B \
  launch/experiments/exp13_refactor_regression/run_13f_branch_warmstart_and_cwd.py \
  --out generated/experiments/exp13_refactor_regression/<new_errata_tag>/13f_warmstart_and_cwd_v2.json
```

---

## 8. 历史快照、当轮清单与统一文档校验

```bash
# 本轮勘误新清单（exp13 连续抓取验收、上轮勘误 via 快照、exp12 第三轮）
sha256sum --quiet -c generated/experiments/exp13_refactor_regression/20261222_1755_continuous_grasp_check/manifest.sha256
(cd generated/experiments/exp13_refactor_regression/src_snapshot_20261222_1715_offline_errata_verify && \
  sha256sum --quiet -c ../20261222_1715_offline_errata_verify/manifest.sha256)
sha256sum --quiet -c generated/experiments/exp12_real_offline/20261222_1715_metrology_errata_verify/manifest.sha256

# 历史快照与既有清单复核（零改写旧清单）
(cd generated/experiments/exp13_refactor_regression/src_snapshot_20261222_1510_exp13_validation && \
  sha256sum --quiet -c ../20261222_1510_exp13_validation/manifest.sha256)
sha256sum --quiet -c generated/experiments/exp11_module_check/20261222_post_refactor_verify/manifest.sha256
(cd generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify_src_snapshot && \
  sha256sum --quiet -c ../20261222_post_refactor_round2_verify/manifest.sha256)
(cd generated/experiments/exp12_real_offline/20261222_1300_real_offline_verify_round1_src_snapshot && \
  sha256sum --quiet -c ../20261222_1300_real_offline_verify/manifest.sha256)
(cd generated/experiments/exp12_real_offline/20261222_145835_real_offline_verify_src_snapshot && \
  sha256sum --quiet -c ../20261222_145835_real_offline_verify/manifest.sha256)
sha256sum --quiet -c generated/experiments/exp12_real_offline/20261222_134315_codex_review_1TMIaB/review.sha256
sha256sum --quiet -c generated/experiments/exp12_real_offline/20261222_164830_codex_review_hF5uof/review.sha256
sha256sum --quiet -c generated/experiments/exp13_refactor_regression/20261222_145921_codex_input_0TcJ19/manifest.sha256
sha256sum --quiet -c generated/experiments/exp13_refactor_regression/20261222_164830_codex_review_ALz2TD/review.sha256

# 统一文档导航与链接检查
python3 -B tools/manage_docs.py check
```

---

## 9. 重构后单幕连续物理抓取验收（无采图后复位，单次短启动）

```bash
# 9.1 单次无头 Isaac Sim 连续 C02 验收（笔记本 RTX 2060 须用 --device cpu；拒绝覆盖已有目录）
PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 /home/xiangchen/miniconda3/envs/env_isaaclab/bin/python -B \
  launch/experiments/exp13_refactor_regression/run_13d_continuous_grasp_check.py \
  --headless --enable_cameras --device cpu --render-gpu 0 --rendering_mode performance \
  --out-dir generated/experiments/exp13_refactor_regression/<new_continuous_tag>

# 9.2 纯 CPU 离线复算已落盘的逐物理步接触 JSONL（不启动 Isaac Sim）
OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD python3 -B \
  launch/experiments/exp13_refactor_regression/run_13d_continuous_grasp_check.py \
  --recheck-jsonl generated/experiments/exp13_refactor_regression/20261222_1755_continuous_grasp_check/continuous_c02_steps.jsonl \
  --out generated/experiments/exp13_refactor_regression/<new_recheck_tag>/offline_contact_recheck.json
```
