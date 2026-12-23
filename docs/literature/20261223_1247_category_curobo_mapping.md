# 给定类别抓取的识别与 cuRobo 局部建图选型

2026-12-23 · literature · Codex · Q2、Q3、Q5、Q12 · 技术建议，尚未定型

**推荐把类别识别和障碍建图分开。** 首先用现成 YOLOE 测试类别提示，同时建立固定类别 YOLO 实例分割对照。用深度把目标像素变成三维点。局部地图保留原始点云和可见性，优先验证 cuRobo V2 自带 Mapper 生成的环境距离场能否与现有货架盒体一起参与规划。未验证的新后端不替代当前规划依据。

## 研究问题与原始来源

### 目标由类别指定，怎么变成三维抓姿

假设用户指定 mug，工作区内有一个目标类别实例，机器人不知道杯子的位置和朝向。RGB 网络给出每个物体的类别、置信度和可见像素。矩形框常含邻物、背景以及杯把内部的空隙，保留实例掩膜更适合提取抓取点。语义分割会把同类像素归在一起，实例分割可将不同杯子分开。两个同类实例都匹配时仍需说明任选或要求进一步指定。单帧实例号不能当作跨视角身份。

对已对齐、已校正的针孔相机图像，深度为光轴方向距离 Z，像素 (u,v) 对应相机点 ((u-cx) Z/fx, (v-cy) Z/fy, Z)。若 RGB 和深度原始视角不同，先按标定做配准。丢弃无效深度，检查边缘前后景混合。相机看不见的杯子背面仍是未知。见 [RealSense 坐标与反投影](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0)。

物体点云只描述已观测表面。物体位姿是物体坐标系相对环境的位置和朝向。抓姿描述夹爪从哪里、以什么方向接近并闭合，一个杯子可有多个抓姿。对按类抓取，已有候选生成器可直接使用目标点云及周围场景。类似输入设计见 [Contact-GraspNet](https://github.com/NVlabs/contact_graspnet)。如果任务需要按特定角度对准已知物体，再考虑 [FoundationPose](https://github.com/NVlabs/FoundationPose) 的 CAD 或少量参考视图路线。

### 识别选型

| 方案 | 适用位置 | 需要验证 |
|---|---|---|
| [YOLOE](https://docs.ultralytics.com/models/yoloe/) | 首批可试 yoloe-26s-seg.pt，以英文类名或视觉示例提出实例掩膜。先不训练，观察现有场景的迁移能力 | 预先固定 mug、bottle、soda can、cardboard box 等提示及别名。封存测试集，单独统计纯色仿真体、纹理物体和实拍 |
| [YOLO26n/s-seg](https://docs.ultralytics.com/tasks/segment/) 或 [YOLO11-seg](https://docs.ultralytics.com/models/yolo11/) | 固定类别主力候选。用 Isaac 实例标注和少量人工复核实拍微调。若需在 Intel NUC 上运行可评估 [OpenVINO 导出](https://docs.ultralytics.com/integrations/openvino/) | [COCO 词表](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml)有 cup、bottle，缺一般包装盒和易拉罐。不能把 cup 自动等同于带把马克杯。未支持类别应单列。注意 [Ultralytics 仓库许可](https://github.com/ultralytics/ultralytics) |
| [Grounded SAM 2](https://github.com/IDEA-Research/Grounded-SAM-2) | 本地 Grounding DINO 定位文字对应物体，SAM 2 输出精细轮廓。适合少量难例对照、实拍预标注后人工复核 | 框漏检、多个相似物体、杯把细节和显存。不同组件与权重分别查许可。多视角独立抓拍需验证关联 |
| [Mask3D](https://github.com/JonasSchult/Mask3D) | 在三维场景中直接做实例分割，可作后续研究参考 | 主流公开示例偏室内扫描。近距离小物、遮挡、点云密度和标注差异要实测，首轮不增加这套训练依赖 |
| [cuRobo Feature Mapping](https://nvlabs.github.io/curobo/latest/getting-started/feature_mapping.html) | 融合 C-RADIO 视觉特征并查询空间语义，适合后续补观或跨视角搜索 | 验证特征分辨率、显存、相似物串联风险。语义相似度不能直接替代精细边界和碰撞检查 |

[本地独立复核](../reviews/2026-12/20261223_1241_category_local_map.md)已确认旧 Lite U-Net 不支持 mug。保留为早期基线，Oracle 仅用于隔离误差与事后评分。冻结模型、输入分辨率、提示、阈值和映射规则再比较。目标类别、物体实例、几何先验分开存储，例如 pudding box 可有 box 家族先验，但不能把所有盒状邻物合成同一个目标。

## 方法与实验边界

### 建图后端的选择

| 后端 | 能力和接入成本 | 建议 |
|---|---|---|
| [cuRobo V2 Mapper](https://nvlabs.github.io/curobo/latest/getting-started/volumetric_mapping.html) | 深度与位姿融合为块稀疏 TSDF，按需生成 ESDF，直接得到规划使用的 VoxelGrid。还可处理已知几何 | 首选 GPU 方案。优先在服务器做停稳抓拍的离线重放，先测单场景 |
| [nvblox](https://github.com/nvidia-isaac/nvblox) 与 [Isaac ROS Nvblox](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/index.html) | GPU TSDF、ESDF，有 ROS 2 与 Nav2 接口。用于 V2 需额外核对距离网格格式、姿态、未知区与更新方式 | 若未来要共享 ROS 地图或研究动态建图再引入。已有 CarNav 负责导航 |
| [Open3D TSDF](https://www.open3d.org/html/tutorial/t_reconstruction_system/integration.html) | 已知位姿下多帧重建、点云与网格复核。接入本项目 V2 距离场另需适配 | 作为独立几何对照，按需使用 |
| [项目现有统一环境](../../mobile_manipulator/perception/unified_local_env.py) | 原始点云、各视角记录、已知空闲和未知区、静态和动态几何、盒体导出 | 保留为观测与可见性依据。现有 CPU 盒体规划对照成本低，不必一次替换所有使用方 |

TSDF 将深度观测融合成物体表面附近的带符号距离，截断带外不提供精确避障余量。ESDF 给出相对于建模障碍的欧氏距离，供碰撞球和轨迹优化使用。已知空闲、占用及未知来自观测证据。距离场中离已知表面很远的点仍可能被遮挡。参见 [cuRoboV2 论文](https://arxiv.org/abs/2603.05493)和[实时建图示例](https://nvlabs.github.io/curobo/latest/reference/live_volumetric_mapping_mpc.html)。后者是固定相机与 Franka MPC 示例，不能直接代替腕部 xArm6 标定和整段规划。

### 项目实际接入点

本机 env_curobo 指向 ~/isaac/third_party/curobo，提交 78fd485，包版本 0.8.0.post1.dev43。按 [V2 接口](https://github.com/NVlabs/curobo)核对，避免混用 v0.7.8 示例。下列路径相对该第三方仓库，仅作源码参考。

- curobo/perception.py 导出 FilterDepth、RobotSegmenter、Mapper。RobotSegmenter 用于剔除机器人本体。输入必须适配本机 xArm6、夹爪状态与相机安装关系。参考[感知 API](https://nvlabs.github.io/curobo/latest/api/curobo.perception.html)。
- curobo/_src/perception/mapper/mapper.py 的 Mapper.integrate(camera_observation=...) 接收批量观测，compute_esdf() 返回 VoxelGrid。curobo/tests/_src/motion/test_motion_planner_esdf.py 包含体素与桌板盒体混合场景。对应[场景 API](https://nvlabs.github.io/curobo/latest/api/curobo.scene.html)中的 Scene 是 SceneCfg 的别名。
- [现有 xArm6 规划器](../../mobile_manipulator/planning/curobo/grasp_planner.py)只初始化 cuboid 缓存并更新盒体场景，尚未向 MotionPlanner 接入该距离场。先独立验证混合场景初始化和连续两版地图更新。仅创建网格或显示网格不能证明规划器读取了新地图。底盘批量 IK 现有盒体接口可继续用于预筛，完整规划再查细节。
- 同级 curobo_mapping_demo 使用相同提交，其 rgbd_mapping/curobo_adapter.py 将相机位姿设为单位变换。可参考深度尺度、数据打包与可视化。保留独立工程边界，避免跨仓隐式依赖。腕部相机必须逐帧使用实际位姿。

## 对本课题的启发

### 同一观测的三个用途

1. **识别与抓姿。** 每帧保存时间、原始 RGB-D、内外参、实测底盘位姿和关节角。按目标实例分割，结合局部深度连续性去除前后景混合点，保留原分辨率目标及周边点云。多视角按类别、三维重合与投影一致性关联，有歧义就保留待确认。避免把同类邻物并到目标里。
2. **几何避障。** 去除机器人本体后，所有有效场景深度均提供障碍证据，包括没有识别出类别的东西。已知且校准过的货架、桌面使用盒体，其他环境用深度距离场。单独保留目标的几何表示与置信边界。初期可保留一份完整深度用于检查，另由同一批记录生成排除可信目标像素的环境层。被遮挡的后方仍未知。不能把目标深度改为最大量程或删除整个包围框。掩膜修正时应重建受影响的地图，避免旧目标残影。
3. **补观决策。** 保留观测射线和每帧来源。优先查左右夹指、掌部、腕部相机、抬升和持物退出通道的可见性。目标没出现也能记录局部障碍。现有统一环境在累计得到 15 个目标点后才锚定目标栅格，建议先建立独立于目标检出的操作区地图，再按目标裁剪。可参考 [Active Grasp](https://github.com/ethz-asl/active_grasp) 的遮挡驱动补观，并考察补观是否改变具体抓法的可行性。

### 坐标、接触与精度

令 T_A_B 把 B 系坐标转换到 A 系，W 为一幕内固定的局部任务系，B 为当前 base_footprint，E 为选定的腕部参考系，C 为光学系，G 为距离网格。逐帧使用 T_W_C(i) = T_W_B(i) × T_B_E(qᵢ) × T_E_C。若 FK 从机械臂基座起算，补入底盘至臂座固定变换。停稳视角仍需校验时间同步、关节反馈和[手眼坐标链](../guides/20261222_real_hardware_plan.md)。规划站位改变时更新 T_B_G = inverse(T_W_B) × T_W_G，同时变换货架盒、目标和抓姿，不能把旧视角重新锚定到新底盘。

- 接近前目标要约束机械臂，闭合时仅许可预期夹指接触，抽出时以持物包络检查邻物及货架并复核原位置残影。目标代理盒整体关闭时还需独立检查非夹持部位，禁止放开邻物碰撞。
- 首轮以现有盒体为基线，小范围比较 TSDF 5/10 mm、ESDF 5/10/20 mm，实际组合按版本支持和显存确定。它们是测点评估值，没有预设合格档。保持深度输入一致，测薄壁杯沿、窄缝及退出通道的漏障和误挡。不能把 20 mm 网格值当成毫米级实测净空，保留原始点云与独立几何核验。既往例子见[多站位融合与分辨率分析](../experiments/platform/exp06_batch3/20261221_task3a_local_env_report.md)。
- **已复现的接口风险。** 本次用 CPU 替身记录 load_scene_from_validator 的 update_world 调用次数。固定底盘、空场景、目标代理盒尺寸 (0.12, 0.04, 0.06) m，中心 (1, 0, 0.55) m。第一次加载后绕 z 轴转 90°，调用数仍为 1，force=True 再加载才变为 2。[源码](../../mobile_manipulator/planning/curobo/grasp_planner.py)的场景签名包括尺寸和中心，缺物体旋转。建议核对完整姿态、启用状态与地图版本，并检查规划器实际接收的网格和碰撞查询。此探针只验证项目封装的刷新逻辑，未运行 GPU 求解，也不说明旧实验已经受影响。

### 如何选出可用方案

| 先回答的问题 | 同输入对照 | 决策依据 |
|---|---|---|
| 能否按类别找到正确目标 | 同一 RGB-D 用人工或受控掩膜、旧模型、YOLOE、固定类别模型。用不同物体、材质、布局分组，实拍单列 | 类别支持、缺席误报、漏检、目标与邻物混入、三维中心及夹持宽度误差。不能只看检出或像素分数 |
| 地图能否支撑避障 | 固定掩膜与位姿，用同一批抓姿和轨迹分别查询盒体与混合距离场。追加障碍移入、移出、原地旋转和底盘改变的对照 | 实际碰撞误放、可行轨迹误拒、最小净空误差、未知区穿越、地图旧值残留、显存峰值和更新延迟 |
| 整体收益来自哪里 | 将识别和地图作为两个独立变量，分别替换再联合。补观前后追踪同一抓姿 | 记录规划变化、正确目标完整取出、误抓、接触、拒止及总时间。离线结果与物理执行分列 |

建议 NUC 继续采集与本地控制，实验室 GPU 服务器先承担识别、建图与 cuRobo 规划。仅有固定相机记录时先核对投影。没有带臂标定记录前，不宣称实机融合或规划精度。若本机需要独立推理，再测试 NUC 端的模型延迟。本轮为文档、源码调研与 CPU 替身探针，未下载模型、安装依赖、更改算法、启动仿真或完成新模型性能对比。
