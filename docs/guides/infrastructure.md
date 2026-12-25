# 基础设施配置与课题代码接入

这份基线可用于编写上层策略、生成抓姿和做离线规划对照。最近一次 [C06 双视回放复核](../reviews/2026-12/20261225_1337_exp21e_closeout.md) 中，4 个候选里 1 个产生了完整计划，随后因持物包络和地图重叠被拒绝。尚未通过在线自主抓取验收。

## 拿到源码后先跑一个例子

独立源码包保留实验脚本和评审记录。第三方源码、模型权重、仿真所需的外部资产和原始实验数据需另行准备。旧版 exp03d 评审引用了相邻 CarNav 仓库的两份文件，单独解压时文档检查会报告这两条链接缺失，不影响下面的 CPU 示例。

在项目根目录使用 Python 3.10、NumPy、SciPy 和 PyYAML。以下命令无需 Isaac Sim、GPU、训练数据、资产或模型权重。建议先在独立环境安装基础依赖。

```bash
python3 -m pip install numpy scipy PyYAML
python3 -B -m mobile_manipulator.modules profile
python3 -B -m tools.diagnostics.demo_infrastructure
python3 -B -m tools.diagnostics.demo_infrastructure --generator centered_analytical
python3 -B -m unittest tests.integration.test_infrastructure_profile
```

[例子源码](../../tools/diagnostics/demo_infrastructure.py) 从一个合成盒体的几何估计开始，生成偏心或居中抓姿，按候选允许的翻转方向做夹爪坐标适配和预抓端点 IK。当前 CPU 对照分别生成 40 和 31 个抓姿。可达端点数按翻转方向计数，无法说明整条路径无碰或物理抓取成功。例子只创建两个 CPU 模块，显式覆盖总配置中的抓姿生成和独立 IK。

## 只改一份配置

编辑 [infrastructure.yaml](../../mobile_manipulator/config/infrastructure.yaml) 的 `selection`。每个算法的参数单独放在 `params` 对应的算法 ID 下，换算法时不会沿用另一个算法的参数。也可复制该文件并通过 `--config` 或 Python 路径参数指定。模型和地图的相对路径按项目根目录解析。查询配置不加载网络。构造时才检查所选方法的依赖和构造参数。

| 配置项 | 当前选择 | 可替换示例 | 上层使用 |
|---|---|---|---|
| segmentation | yoloe_text_seg | yolo26_coco_seg、semantic_lite_unet | predict 传入 RGB、深度和任务类别，返回目标与障碍掩膜 |
| mapping | nvblox_torch_mapper | curobo_v2_mapper | integrate_frame 积分，compute_esdf_grid 返回距离场和元数据 |
| grasp_generation | edgegrasp_std | offcenter_analytical、centered_analytical、vgn_pretrained | generate 接收 GraspObservationInput |
| reachability | comfort_rm4d | none | 可达性先验，none 返回 Python 的 None |
| ik | dls_constrained_ik | curobo_batch_ik | 独立 solve_one 或 solve_batch，不能替换规划器内部 IK |
| grasp_planning | curobo_grasp_planner | self_grasp_planner_6d | plan_grasp，另做轨迹与持物安全核验 |

```bash
python3 -B -m mobile_manipulator.modules categories
python3 -B -m mobile_manipulator.modules list --availability configurable
python3 -B -m mobile_manipulator.modules show nvblox_torch_mapper
python3 -B -m mobile_manipulator.modules profile --set mapping=curobo_v2_mapper --set segmentation=yolo26_coco_seg
python3 -B -m mobile_manipulator.modules profile --set grasp_planning=self_grasp_planner_6d --build grasp_planning
```

`--set` 只影响本次进程，`--build` 只实例化指定模块。受控真值和退化分割仅用于对照。类别匹配、观测坐标、排除掩膜和未知空间处理仍由任务代码负责。两种 ESDF 建图器共享输入输出约定，配置中的范围和中心针对 C06 货架，变换场景后需要重新核对。

## 给高层策略留出的接口

新实验可在每个工作进程加载同一个配置，按需创建模块，重复使用实例。在实验目录记录 `resolved_config()`，另记录实际输入、权重版本与随机种子。

```python
from mobile_manipulator.modules import load_infrastructure

profile = load_infrastructure(overrides={"grasp_generation": "offcenter_analytical"})
generator = profile.create("grasp_generation")
# proposals = generator.generate(obs)  # obs 由任务提供
print(profile.resolved_config())
```

- [任务输入与候选接口](../../mobile_manipulator/grasping/interface.py) 规定目标点云、邻物点云、底盘与相机位姿、候选方向和单位。可在此处接入候选排序或选择策略。
- [局部环境融合](../../mobile_manipulator/perception/unified_local_env.py) 管理多视角数据。两种 ESDF 后端负责体素建图。规划器是否消费 ESDF 要在调用处显式决定，21E 采用盒体规划和独立地图核验。
- [早期主动观察环境](../../mobile_manipulator/envs/active_view_env.py) 可供参考。新强化学习环境按阶段独立放入 `mobile_manipulator/envs/`，将策略与训练入口分离，训练入口放在新实验目录。优先让策略选择观察、换位或抓姿，沿用已有的规划、碰撞核验和控制保护。不得向策略输入事后真值。
- [旧配置入口](../../mobile_manipulator/modules/pipeline.py) 的四类实验可显式传入 `profile.section("ik")` 等配置段。历史脚本和 GUI 保留原参数，编辑新配置不会改写已归档实验。底盘、关节、相机、夹爪与运行默认值仍在 [config/values](../../mobile_manipulator/config/values/)。

## 从 CPU 示例扩展到实际实验

源码包包含运行时运动学参考文件。完整仿真资产、实验回放、RM4D 地图、第三方仓库和权重需要另行准备。先查 [第三方依赖](../../third_party/README.md) 和各模块的 `show` 输出。部分历史命令记录了原工作站的绝对路径，迁移时应按本机修改。

| 原环境名 | 对应模块与额外资源 |
|---|---|
| env_vision_seg | YOLOE、YOLO26，需模型权重，YOLOE 还需要文本编码器 |
| env_nvblox | nvblox_torch 与匹配的 CUDA、PyTorch |
| env_edgegrasp | EdgeGrasp、PyG、上游源码和模型权重 |
| env_curobo | 项目内固定版本的 cuRobo、CUDA、PyTorch |
| env_isaaclab | Isaac Sim、Isaac Lab 和机器人、场景资产 |

总配置按进程选模块，不自动切换 Conda 环境。跨进程可参考 [21E 分阶段命令](../../launch/experiments/exp21_offline_exec_prep/COMMAND.md)。复用真实数据时要核对采集身份、场景、候选、地图和实际起点。启动在线抓取前应先解决 [21E 评审中列出的剩余问题](../reviews/2026-12/20261225_1337_exp21e_closeout.md)。
