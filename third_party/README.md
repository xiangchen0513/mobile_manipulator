# 仿真项目的第三方源码

从 `mobile_manipulator` 仓库根目录运行。第三方源码与本项目适配代码分开。上游仓库保留独立 Git 历史、许可证和资产声明，主仓库只跟踪本说明和自己的适配代码。目录被忽略，复制主仓库到服务器时要另行同步源码或按下文恢复。

## cuRobo

- 源码放在 `third_party/curobo/`，上游为 [NVlabs/curobo](https://github.com/NVlabs/curobo)，固定提交 `78fd485fa82d9b9a063fb4985e371814587e666a`。本机版本 `0.8.0.post1.dev43`，版本号可能随 Git 标签变化，以提交为准。
- 当前目录是完整的独立克隆，无外部软链接、共享 Git 对象或运行时取源要求。许可证见上游 `LICENSE` 和 `LICENSE_ASSETS`。保持上游源码干净，适配代码放在主仓库，实验入口放在 `launch/experiments/`。
- 已有 `env_curobo` 的全局 editable 安装仍指向旧位置。为避免影响其他工程，本项目只对当前进程指定源码目录。务必核对实际导入路径。新机器安装依赖时用独立环境，从项目内的这份源码安装，勿覆盖 Isaac Lab 环境。

新机器缺少源码且目标目录不存在时，可执行以下命令。已存在时先查版本与本地修改，不覆盖。

```bash
git clone https://github.com/NVlabs/curobo.git third_party/curobo
git -C third_party/curobo switch --detach 78fd485fa82d9b9a063fb4985e371814587e666a
```

本机快速核对与运行示例。以下命令使用独立子 shell，退出后原有 Python 环境不变。

```bash
(
  set -e
  export PYTHONPATH="$PWD/third_party/curobo"
  export MPLBACKEND=Agg
  PY="$HOME/miniconda3/envs/env_curobo/bin/python"
  git -C third_party/curobo rev-parse HEAD
  "$PY" -B -c 'import curobo, pathlib; print(curobo.__file__, curobo.__version__); assert pathlib.Path(curobo.__file__).resolve().is_relative_to(pathlib.Path("third_party/curobo").resolve())'
  "$PY" -B -m curobo.examples.getting_started.motion_planning --mode all --output-dir "generated/experiments/exp05_curobo/$(date +%Y%m%d_%H%M%S)_franka"
)
```

检查两条成功消息和轨迹信息，不能只看进程退出码。本例使用 Franka 和箱形障碍。移植 xArm6 时另行校验关节顺序、TCP、碰撞几何、接触授权和持物退出（项目适配见 `mobile_manipulator/planning/curobo_xarm6_model.py` 与 `curobo_grasp_planner.py`）。

## VGN

- 源码放在 `third_party/vgn/`，上游为 [ethz-asl/vgn](https://github.com/ethz-asl/vgn)，固定提交 `d7af0622433f52ae88ebe81533f12b46b33e951a`。保持上游源码只读、零改动；平台纯在线 TSDF 构造与夹爪帧适配代码放在主仓库 `mobile_manipulator/perception/vgn_grasp_generator.py`，实验入口放在 `launch/experiments/exp05_vgn/`。
- **代码许可与权重来源**：上游代码仓库许可为 **BSD-3-Clause**（见 `third_party/vgn/LICENSE`）。官方预训练权重与示例数据按上游 README 提供的 Google Drive 链接（ID：`1MysYHve3ooWiLq12b58Nm8FWiFBMH-bJ`）下载至忽略目录 `generated/weights/vgn/`，**不混入源码**；压缩包内未附单独的权重许可证文件（沿用仓库研究使用声明）。本地文件校验值：
  - `generated/weights/vgn/data.zip`（6,522,850 B）：SHA256 `00645654bebeddd82d6309c52e4808a09577c0e56bf64cc72a76a9fc24578029`
  - `generated/weights/vgn/data/models/vgn_conv.pth`：SHA256 `ba3391d0805e9c9b178cd18106866313cee808ff2b654f689663e92a814cec4b`
- 依赖隔离：可复用 `env_curobo`（PyTorch + SciPy）运行推理，无 ROS 环境时仅在内存中为 `vgn.vis` 注入空桩，不修改上游磁盘文件；无 Open3D 时使用与 Open3D `UniformTSDFVolume.cpp` 逐行对齐的纯 NumPy 窄带 TSDF 积分器。

新机器缺少源码且目标目录不存在时，可执行以下命令恢复源码：

```bash
git clone https://github.com/ethz-asl/vgn.git third_party/vgn
git -C third_party/vgn switch --detach d7af0622433f52ae88ebe81533f12b46b33e951a
```

本机快速核对与原生预训练合成箱自检：

```bash
(
  set -e
  export PYTHONPATH="$PWD"
  PY="$HOME/miniconda3/envs/env_curobo/bin/python"
  git -C third_party/vgn rev-parse HEAD
  "$PY" -Bu launch/experiments/exp05_vgn/verify_vgn_upstream_and_adapter.py
)
```

## GraspGen-X

- 源码放在 `third_party/GraspGenX/`，上游为 [NVlabs/GraspGenX](https://github.com/NVlabs/GraspGenX)，固定提交 `16349a5c5d5cea1da6c3b0541d60c8312f0b0db6`（包版本 `1.0.0`）。保持上游源码只读、零改动；平台自定义冻结夹爪适配放在 `mobile_manipulator/perception/graspgenx_adapter.py`，实验入口放在 `launch/experiments/exp06_batch3/`。
- **代码许可与权重来源**：
  - 上游源码许可：**Apache-2.0**（见 `third_party/GraspGenX/LICENSE`）。
  - 官方预训练权重：HuggingFace [`adithyamurali/GraspGenXModel`](https://huggingface.co/adithyamurali/GraspGenXModel)（提交 `7c834043c11a11417e31d6d5ea9355801e40a2c1`，**NVIDIA Open Model License**），下载至忽略目录 `generated/weights/graspgenx/graspgenx_checkpoints/`：
    - `release/gen/epoch_736.pth`（1,154.82 MB，生成器 `ptv3vanilla + sweep_volume_v2`）：SHA256 `8b55f31cdb8340a573b4df27b027c15cff326bd6debcb389bf631d2aaab7ac44`
    - `release/dis/epoch_1056.pth`（461.47 MB，判别器 `ptv3vanilla + sweep_volume_v2`）：SHA256 `cbf3f3bdb2e4c03fca8486ed24de0e6a8a859e6bd22bce2f1434a610335abd3e`
  - 官方标准夹爪描述集：HuggingFace [`adithyamurali/gripper_descriptions`](https://huggingface.co/datasets/adithyamurali/gripper_descriptions)（提交 `19a03c00d19aeaf052d0f6801f0041982d676e8a`，共 26 款官方夹爪配置），存放于 `generated/weights/graspgenx/gripper_descriptions/`；本平台冻结平行夹爪描述 `xarm_parallel_frozen` 由代码自动导出至 `generated/weights/graspgenx/custom_grippers/xarm_parallel_frozen/`。
- **依赖隔离与运行条件**：独立 conda 环境 `env_graspgenx`（Python 3.11 + `torch==2.6.0+cu124` + `diffusers==0.43.0` + `trimesh==4.5.3` + `omegaconf==2.4.0` + `plotly==7.2.0`，editable 安装 `third_party/GraspGenX`）。官方 release 使用纯 PyTorch SDPA 后端 `ptv3vanilla`，在 Turing `sm_75`（RTX 2060 6 GB）上零 FlashAttention2 / TensorRT 编译即可原生运行（推理峰值显存 `< 850 MB`）。

新机器恢复源码：

```bash
git clone https://github.com/NVlabs/GraspGenX.git third_party/GraspGenX
git -C third_party/GraspGenX switch --detach 16349a5c5d5cea1da6c3b0541d60c8312f0b0db6
```

本机官方参考验证与自定义冻结夹爪回放命令：

```bash
"$HOME/miniconda3/envs/env_graspgenx/bin/python" launch/experiments/exp06_batch3/download_and_verify_graspgenx.py
"$HOME/miniconda3/envs/env_graspgenx/bin/python" launch/experiments/exp06_batch3/run_task3b_graspgenx_replay.py --also-dense-side
```

## Edge-Grasp-Network (VN-EdgeGraspNet & EdgeGraspNet)

- 源码放在 `third_party/edge_grasp_network/`，上游为 [HaojHuang/Edge-Grasp-Network](https://github.com/HaojHuang/Edge-Grasp-Network)（ICRA 2023），固定提交 `4a38e4a08a00fc61bc4d51098eb0e01c4a28cd47`。保持上游源码只读、零改动；平台适配器放在 `mobile_manipulator/perception/edgegrasp_adapter.py`，实验入口放在 `launch/experiments/exp06_batch3/run_task3c_edgegrasp_replay.py`。
- **代码许可与权重来源**：
  - 上游源码与自带预训练权重均在 **MIT License** 下发布（见 `third_party/edge_grasp_network/LICENSE`），预训练权重直接位于仓库 `pretrained_model/vn_edge_grasp_net/`（`ckpt-105`）与 `pretrained_model/edge_grasp_net/`（`ckpt-180`）：
    - `vn_edgegrasp` (`ckpt-105`, SE(3) 等变 Vector Neurons):
      - `local_emd_model-ckpt-105.pt`: SHA256 `4666e76ade5bc13113b7fe75b4220f2739ad53b1d1917ebe619549c24b75b1fb`
      - `global_emd_model-ckpt-105.pt`: SHA256 `b01d13962d224d1c63a5b6f7ae2a79f78902c27c246ff3a0234873ffe9d75806`
      - `classifier_model-ckpt-105.pt`: SHA256 `b227c34ebada3151b3735e8837d7975e3cf2b4015336aae33c3212c57e712a56`
      - `std-ckpt-105.pt`: SHA256 `4f19fe8f7f0988446bc013e1cedfb8cfc1f415b099e99666ae066b16080400d1`
    - `edgegrasp_std` (`ckpt-180`, 标准局部图卷积对照):
      - `local_emd_model-ckpt-180.pt`: SHA256 `94f05bd600db2b34c18ce1944c3bbf78df93d053b77ef803bed511db92a3daf9`
      - `global_emd_model-ckpt-180.pt`: SHA256 `debfac75185bc531097f54123a45bca738a317da760ec76aad2cacd7db61b324`
      - `classifier_model-ckpt-180.pt`: SHA256 `7efd7f8bc5387aed91de3d68bf1b8376a9350f4eaae0ff4cdb22d3dfd07b4809`
- **依赖隔离**：独立 conda 环境 `env_edgegrasp`（克隆自 `env_graspgenx`，追加 `torch_scatter-2.1.2+pt26cu124`、`torch_cluster-1.6.3+pt26cu124`、`torch_geometric==2.8.1`）。因 PyG 2.8 将 `PointConv` 重命名为 `PointNetConv` 且默认路由 `radius/knn_graph` 至 `pyg-lib`，适配器仅在运行时内存注入兼容别名，零触碰上游文件。

新机器恢复源码与本机运行命令：

```bash
git clone https://github.com/HaojHuang/Edge-Grasp-Network.git third_party/edge_grasp_network
git -C third_party/edge_grasp_network switch --detach 4a38e4a08a00fc61bc4d51098eb0e01c4a28cd47
"$HOME/miniconda3/envs/env_edgegrasp/bin/python" launch/experiments/exp06_batch3/run_task3c_edgegrasp_replay.py --also-std
```
