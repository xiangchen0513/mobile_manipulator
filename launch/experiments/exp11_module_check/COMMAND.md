# `exp11_module_check` 模块化重构查询、切换与离线验证复现命令

> 所有命令均在仓库根目录 `/home/xiangchen/isaac/projects/mobile_manipulator` 下执行；本批次不启动 Isaac Sim，不修改冻结物理基线，GPU 环境请串行执行。

---

## 1. 模块目录一键查询（基础 Python 环境，零 Torch/cuRobo/Isaac/Matplotlib 依赖）

```bash
# 查看 12 大功能类别总览
python3 -B -m mobile_manipulator.modules categories

# 列出全部 56 个模块实现及其可用方式与验证状态
python3 -B -m mobile_manipulator.modules list

# 仅查看抓取位姿生成器的可配置项
python3 -B -m mobile_manipulator.modules list --category grasp_generation

# 查看单个算法的详细说明（输入/输出/环境/权重/限制/示例）
python3 -B -m mobile_manipulator.modules show offcenter_analytical
python3 -B -m mobile_manipulator.modules show curobo_batch_ik
python3 -B -m mobile_manipulator.modules show curobo_grasp_planner

# 导出完整中文 Markdown 模块能力表
python3 -B -m mobile_manipulator.modules markdown
```

---

## 2. 配置驱动模块切换运行示例（短 YAML + `--set` 覆盖）

### 2.1 分割器切换（`segmentation`）

```bash
# 理想受控上界对照（基础环境）
python3 -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/seg_oracle.yaml

# 参数化退化 N2_moderate seed=101（基础环境）
python3 -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/seg_oracle.yaml \
  --set segmentation.method=degraded_controlled \
  --set segmentation.params.condition_id=N2_moderate \
  --set segmentation.params.seed=101

# 只读回放预存掩膜（基础环境）
python3 -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/seg_oracle.yaml \
  --set segmentation.method=replay_precomputed_masks

# 轻量语义分割网络纯 RGB 在线推理（env_curobo）
$HOME/miniconda3/envs/env_curobo/bin/python -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/seg_oracle.yaml \
  --set segmentation.method=semantic_lite_unet \
  --set segmentation.params.device=cpu
```

### 2.2 抓取位姿生成器切换（`grasp_generation`）

```bash
# 方法 C：非中心+局部倾角解析（基础环境）
python3 -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml

# 方法 A：中心对称解析基线（基础环境）
python3 -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml \
  --set grasp_generation.method=centered_analytical

# 方法 C 消融版：关闭非中心抽出联动（基础环境）
python3 -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml \
  --set grasp_generation.method=offcenter_pos_only

# 只读历史候选缓存回放（基础环境，显式标注 cached_readonly_replay）
python3 -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml \
  --set case_id=C08_shelf_mug_handle_back \
  --set reachability.prior=none \
  --set rm4d_min_threshold=null \
  --set k_plan_budget=32 \
  --set grasp_generation.method=cached_proposals_readonly \
  --set grasp_generation.params.cache_path=generated/experiments/exp06_batch3/edgegrasp/edgegrasp_std_raw_proposals.json

# 实时学习网络：VGN（env_curobo）
$HOME/miniconda3/envs/env_curobo/bin/python -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml \
  --set reachability.prior=none \
  --set evaluate_four_stages=false \
  --set grasp_generation.method=vgn_pretrained \
  --set grasp_generation.params.device=cpu \
  --set grasp_generation.params.use_open3d_if_available=false

# 实时学习网络：EdgeGraspNet-std（env_edgegrasp，串行 GPU）
$HOME/miniconda3/envs/env_edgegrasp/bin/python -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml \
  --set case_id=C08_shelf_mug_handle_back \
  --set reachability.prior=none \
  --set evaluate_four_stages=false \
  --set grasp_generation.method=edgegrasp_std \
  --set grasp_generation.params.device=cuda \
  --set grasp_generation.params.seed=42 \
  --set grasp_generation.params.max_return_grasps=50

# 实时学习网络：GraspGen-X Diffusion（env_graspgenx，串行 GPU）
$HOME/miniconda3/envs/env_graspgenx/bin/python -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml \
  --set case_id=C02_shelf_simple_box \
  --set reachability.prior=none \
  --set evaluate_four_stages=false \
  --set grasp_generation.method=graspgenx_diff \
  --set grasp_generation.params.num_grasps=64 \
  --set grasp_generation.params.seed=42
```

### 2.3 独立 IK 求解器切换（`ik`）

```bash
# 自研纯 CPU 受限 DLS IK（基础环境）
python3 -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/ik_dls.yaml

# cuRobo GPU 批量独立 IK（env_curobo）
PYTHONPATH=$PWD/third_party/curobo:$PWD \
  $HOME/miniconda3/envs/env_curobo/bin/python -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/ik_dls.yaml \
  --set ik.method=curobo_batch_ik \
  --set ik.params.capacity=8 \
  --set ik.params.num_seeds=8 \
  --set ik.params.seed=42 \
  --set ik.params.diagnostic=full \
  --set ik.params.per_slot=true
```

### 2.4 完整 6-DoF 抓取规划器切换（`full_plan`）

```bash
# 自研 GraspPlanner6D（内部绑定 dls_constrained_ik + 15 轴 OBB 审计，基础环境）
python3 -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/plan_self.yaml \
  --set case_tag=C02_pos_offcenter

# 负例复现（C10 障碍拦截 L4_approach）
python3 -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/plan_self.yaml \
  --set case_tag=C10_rej_offcenter

# cuRobo v2 GPU 绕障规划器（内部绑定 curobo_internal_ik + 独立 15 轴 OBB 审计，env_curobo）
PYTHONPATH=$PWD/third_party/curobo:$PWD \
  $HOME/miniconda3/envs/env_curobo/bin/python -B -m mobile_manipulator.modules run \
  --config launch/experiments/exp11_module_check/configs/plan_self.yaml \
  --set case_tag=C02_pos_offcenter \
  --set grasp_planning.method=curobo_grasp_planner \
  --set grasp_planning.params.limit_mode=comfort \
  --set grasp_planning.params.collision_sphere_buffer=0.002 \
  --set grasp_planning.params.warmup_iterations=2
```

---

## 3. 重构前后配对等价性验证命令（串行执行）

```bash
# 1) 基础 CPU 等价性 + AST 导入审计 + 在线/离线物理隔离 + 严格报错验证
python3 -B launch/experiments/exp11_module_check/verify_modular_equivalence.py --mode cpu
python3 -B launch/experiments/exp11_module_check/verify_modular_equivalence.py --mode cpu_offline_eval

# 2) env_curobo 配对验证（LiteSegUNet + VGN + BatchIK + CuRoboGraspPlanner）
PYTHONPATH=$PWD/third_party/curobo:$PWD \
  $HOME/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp11_module_check/verify_modular_equivalence.py --mode curobo

# 3) env_edgegrasp 配对验证（EdgeGraspNet-std live）
$HOME/miniconda3/envs/env_edgegrasp/bin/python -B \
  launch/experiments/exp11_module_check/verify_modular_equivalence.py --mode edgegrasp

# 4) env_graspgenx 配对验证（GraspGen-X Diffusion live）
$HOME/miniconda3/envs/env_graspgenx/bin/python -B \
  launch/experiments/exp11_module_check/verify_modular_equivalence.py --mode graspgenx
```

---

## 4. 日常分类离线单元测试命令

```bash
# A. 当前正式研究核心测试（perception + grasping + scenes + integration，共 39 项）
python3 -B -m unittest discover -s tests/perception -t . -v && \
python3 -B -m unittest discover -s tests/grasping -t . -v && \
python3 -B -m unittest discover -s tests/scenes -t . -v && \
python3 -B -m unittest discover -s tests/integration -t . -v

# B. 基础平台无仿真离线测试（39 项）
python3 -B -m unittest \
  tests.foundation.test_contact_safety \
  tests.foundation.test_launch_device \
  tests.foundation.test_sim_runtime_commands -v

# C. 历史专项离线测试（9 项）
python3 -B -m unittest discover -s tests/legacy -t . -v
```

---

## 5. 第五至第七批 15 份历史校验清单独立复核命令（基于 `git archive 76b410c`）

```bash
sha256sum --quiet -c generated/archives/pre_modular_76b410c/manifests.sha256
TMP=$(mktemp -d)
trap "rm -rf $TMP" EXIT
git archive 76b410c | tar -x -C "$TMP"
ln -s "$PWD/generated" "$TMP/generated"
ln -s "$PWD/third_party" "$TMP/third_party"
ln -s "$PWD/description" "$TMP/description"
while read -r _ manifest; do
  (cd "$TMP" && sha256sum --quiet -c "$manifest")
done < generated/archives/pre_modular_76b410c/manifests.sha256
```

---

## 6. 第二轮补充验证与实机只读离线处理命令（独立目录，不覆盖首轮产物）

```bash
# 1) 查询实机只读目录登记项（基础 Python，零 ROS/Isaac/Torch 导入）
python3 -B -m mobile_manipulator.modules list --category scene_io
python3 -B -m mobile_manipulator.modules show real_nuc_static_capture
python3 -B -m mobile_manipulator.modules show real_rgbd_replay

# 2) 服务器端离线校验两组 50 帧真实 RGB-D 录像并生成光学系 PLY/PNG/HTML 可视化（显式传入目录）
python3 -B -m mobile_manipulator.perception.real_replay \
  ../curobo_mapping_demo/outputs/abc_20261203_175952/capture/frames \
  --frame-index 0 --stem abc_20261203_175952_f0000 \
  --out-dir generated/real_io/20261222_server_offline_verify

python3 -B -m mobile_manipulator.perception.real_replay \
  ../curobo_mapping_demo/outputs/abc_20261203_181103/capture/frames \
  --frame-index 0 --stem abc_20261203_181103_f0000 \
  --out-dir generated/real_io/20261222_server_offline_verify

# 3) 第二轮 CPU 补充验证（AST 零 ROS/Isaac 解耦 + 4 来源目录 + 实拍复核 + 17 类抓姿反例 + CPU 严格判据）
python3 -B launch/experiments/exp11_module_check/verify_round2_supplement.py --mode cpu \
  --real-capture-dir ../curobo_mapping_demo/outputs/abc_20261203_175952/capture/frames \
  --real-capture-dir ../curobo_mapping_demo/outputs/abc_20261203_181103/capture/frames

# 4) 第二轮小样本 env_curobo 配对验证（仅 VGN CPU 严格判据 + cuRobo 规划器 3 例分段端点/长度/4 阶段 OBB）
PYTHONPATH=$PWD/third_party/curobo:$PWD \
  $HOME/miniconda3/envs/env_curobo/bin/python -B \
  launch/experiments/exp11_module_check/verify_round2_supplement.py --mode curobo_small

# 5) NUC 采集器合成 ROS 消息本地离线自检（仅当本机安装 ROS 2 Humble 时，无节点初始化/无设备访问）
source /opt/ros/humble/setup.bash && python3 -B -m mobile_manipulator.real_io.check_offline -v

# 6) 第二轮扩展后的日常离线单测全集（98 项基础 Python + env_curobo 4 项并行夹爪控制测试）
python3 -B -m unittest discover -s tests/perception -t . -v && \
python3 -B -m unittest discover -s tests/grasping -t . -v && \
python3 -B -m unittest discover -s tests/scenes -t . -v && \
python3 -B -m unittest discover -s tests/integration -t . -v && \
python3 -B -m unittest \
  tests.foundation.test_contact_safety \
  tests.foundation.test_launch_device \
  tests.foundation.test_sim_runtime_commands \
  tests.foundation.test_scene_roles_and_config_extensions -v && \
python3 -B -m unittest discover -s tests/legacy -t . -v

# 7) 核验首轮与第二轮独立 SHA256 清单
sha256sum --quiet -c generated/experiments/exp11_module_check/20261222_post_refactor_verify/manifest.sha256
sha256sum --quiet -c generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify/manifest.sha256
```
