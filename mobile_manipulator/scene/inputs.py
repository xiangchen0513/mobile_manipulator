"""场景、传感与输入能力目录（严格区分 4 类观测来源与事后离线真值）。

四类观测来源：
1. `sim_online_capture`  — Isaac Sim 仿真在线采集（`WristCamera`）
2. `sim_data_replay`     — 仿真数据只读回放（`obs_replay_v1`）
3. `real_online_capture` — NUC 实机只读在线采集（`real_io.capture`，独立部署、真机未测）
4. `real_data_replay`    — 实机数据只读回放与相机光学系处理（`real_io.records` + `perception.real_replay`）

事后离线真值加载器（`offline_gt_only`）仍物理隔离于 `evaluation/`，严禁流入任何在线或实机路径。
基础环境查询本目录不得触发 ROS、Isaac Sim、Torch 或 CUDA 导入。
"""
from __future__ import annotations

from dataclasses import dataclass

from mobile_manipulator.modules.spec import CategorySpec, ModuleOption
from mobile_manipulator.scene.scene_cfg import (
    build_constrained_shelf_scene_cfg,
    build_open_table_scene_cfg,
    get_scene_cfg,
    list_scene_presets,
)


@dataclass(frozen=True)
class ObservationSourceSpec:
    """四类合法观测来源的轻量声明（严格与 offline_gt_only 隔离）。"""
    source_id: str
    title_zh: str
    domain: str               # 'sim' | 'real'
    mode: str                 # 'online_capture' | 'data_replay'
    option_id: str
    deployment_node: str      # 'gpu_server_isaac' | 'gpu_server_cpu' | 'nuc_standalone'
    default_frame: str
    summary_zh: str


OBSERVATION_SOURCES: tuple[ObservationSourceSpec, ...] = (
    ObservationSourceSpec(
        source_id='sim_online_capture',
        title_zh='仿真在线采集',
        domain='sim',
        mode='online_capture',
        option_id='wrist_rgbd_camera_sim',
        deployment_node='gpu_server_isaac',
        default_frame='world + camera_optical',
        summary_zh='Isaac Sim 实时渲染腕部 D435 RGB-D 与仿真相机位姿。',
    ),
    ObservationSourceSpec(
        source_id='sim_data_replay',
        title_zh='仿真数据回放',
        domain='sim',
        mode='data_replay',
        option_id='online_observation_replay',
        deployment_node='gpu_server_cpu',
        default_frame='world + camera_optical',
        summary_zh='零 Isaac 加载 obs_replay_v1 在线视图缓存（含预存受控掩膜与理想底盘位姿）。',
    ),
    ObservationSourceSpec(
        source_id='real_online_capture',
        title_zh='NUC 实机只读在线采集',
        domain='real',
        mode='online_capture',
        option_id='real_nuc_static_capture',
        deployment_node='nuc_standalone',
        default_frame='camera_color_optical_frame',
        summary_zh='在实车 NUC 独立解压运行，只读订阅 CarNav 已运行话题并打包静止视角 NPZ（无动作输出，真机未测）。',
    ),
    ObservationSourceSpec(
        source_id='real_data_replay',
        title_zh='实机数据只读回放',
        domain='real',
        mode='data_replay',
        option_id='real_rgbd_replay',
        deployment_node='gpu_server_cpu',
        default_frame='camera_color_optical_frame',
        summary_zh='在 GPU 服务器离线校验整组实拍 NPZ、反投影相机光学系点云并显式核查缺失信息边界（禁填伪外参/真值）。',
    ),
)

OBSERVATION_SOURCE_IDS: tuple[str, ...] = tuple(s.source_id for s in OBSERVATION_SOURCES)

SCENE_IO_CATEGORY = CategorySpec(
    category_id='scene_io',
    order=1,
    title_zh='场景、传感与输入',
    package_path='mobile_manipulator/scene/, mobile_manipulator/sensors/, mobile_manipulator/real_io/, mobile_manipulator/perception/{capture,real}/',
    summary_zh='两类正式物理环境（50 cm 开放桌面 / 50 cm 底板 35 cm 主净空三层受限货架）+ empty 调试环境、scene/legacy 历史预设，以及四类观测来源（仿真在线采集 / 仿真数据回放 / NUC 实机在线采集 / 实机数据回放）与物理隔离的事后真值加载器。',
    switchable_via_config=False,
    options=(
        ModuleOption(
            option_id='scene_presets_cfg',
            category_id='scene_io',
            title_zh='正式物理场景目录与参数化工厂（Scene）',
            summary_zh='正式研究仅对外暴露 open_table_50 与 constrained_shelf_35（另保留 empty 调试空场）；30 cm 净空与 mixed/ycb/builtin 通过参数选择，历史 ID 由 resolve_legacy_scene_cfg 隔离回读。',
            impl_path='mobile_manipulator/scene/catalog.py & scene/{open_table,constrained_shelf,shared}/',
            availability='standalone_only',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='公开场景名（empty / open_table_50 / constrained_shelf_35）及资产包/净空/围板参数',
            outputs_zh='OpenTableSceneCfg / ConstrainedShelfSceneCfg / None（历史回读层可返回 UnifiedShelfSceneCfg / MultiObjectTableSceneCfg / TabletopSceneCfg）',
            env_deps_zh='读取配置与推导建图工作区仅需基础环境；实际建场需 env_isaaclab',
            limitations_zh='明确区分 Scene（物理结构）、Scenario（任务布局 tasks/scenarios/）、Experiment（实验协议）与 Episode；三层货架拒绝 include_ceiling=False；在线流程只允许读取静态固定结构 static_box_specs()',
            example_zh="get_formal_scene_cfg('constrained_shelf_35', clearance_m=0.35, asset_pack='mixed')",
        ),
        ModuleOption(
            option_id='wrist_rgbd_camera_sim',
            category_id='scene_io',
            title_zh='[仿真在线采集] 腕部 D435 RGB-D 仿真采集器',
            summary_zh='Isaac Sim 腕部针孔 RGB-D 与实例分割帧采集（fx=fy=610.507, 640×480, ROS optical 约定）。',
            impl_path='mobile_manipulator/sensors/wrist_camera.py::WristCamera',
            availability='standalone_only',
            verification_status='verified_historical',
            online_safe=True,
            inputs_zh='SimulationRuntime 实时仿真状态',
            outputs_zh='RGBDFrame（RGB、米制深度、有效深度掩膜、内参 K、T_world_optical）',
            env_deps_zh='env_isaaclab（需启动 Isaac Sim，本轮不启动）',
            limitations_zh='仅仿真在线采集使用；无物理仿真时请改用 online_observation_replay',
            example_zh='from mobile_manipulator.sensors.wrist_camera import WristCamera',
            extra={'observation_source': 'sim_online_capture', 'deployment_node': 'gpu_server_isaac'},
        ),
        ModuleOption(
            option_id='online_observation_replay',
            category_id='scene_io',
            title_zh='[仿真数据回放] 纯在线仿真观测回放加载器（obs_replay_v1）',
            summary_zh='零 Isaac Sim 加载仿真缓存 online_meta.json 与 view_*.npz，严禁触碰 offline_gt_meta.json / offline_gt.npz。',
            impl_path='mobile_manipulator/perception/capture/online_replay.py::load_online_observation_case',
            availability='readonly_replay',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='case_dir（如 generated/experiments/exp04_batch1_diag/obs_replay_v1/C02_shelf_simple_box）与 max_views',
            outputs_zh='OnlineReplayCase（RGB-D、内参、仿真相机/底盘位姿、静态结构、受控预存掩膜及来源标记）',
            env_deps_zh='基础环境（纯 NumPy）',
            limitations_zh='仅适用仿真回放：预存 target_mask/obstacle_mask 为受控回放掩膜且使用 IdealSimBasePoseProvider，严禁套用于实机数据',
            example_zh="load_online_observation_case('generated/experiments/exp04_batch1_diag/obs_replay_v1/C02_shelf_simple_box', max_views=2)",
            extra={'observation_source': 'sim_data_replay', 'deployment_node': 'gpu_server_cpu'},
        ),
        ModuleOption(
            option_id='real_nuc_static_capture',
            category_id='scene_io',
            title_zh='[实机在线采集] NUC 腕部 D435 与 xArm6 静止视角只读采集器',
            summary_zh='可独立打包解压到实车 NUC（generated/real_io/20261222_readonly/real_io_nuc.tar.gz），只读订阅 CarNav 已运行 ROS 2 话题并写入 nuc_static_v1 NPZ，不发布任何控制动作。',
            impl_path='mobile_manipulator/real_io/capture.py::StaticCapture',
            availability='standalone_only',
            verification_status='unverified',
            online_safe=True,
            inputs_zh='CarNav 已运行的 /camera/camera/{color,aligned_depth_to_color}/{image_raw,camera_info} 及可选同机 /arm/teleop/status',
            outputs_zh='静止视角目录（frame_0000.npz.. + complete.json，含时间戳、双 CameraInfo、标定签名与可选停稳机械臂反馈快照）',
            env_deps_zh='实车 NUC ROS 2 Humble（rclpy/message_filters/sensor_msgs/std_msgs）+ NumPy；零 Isaac/Torch/CUDA/主包依赖',
            limitations_zh='真机现场未测（仅通过 real_io/check_offline.py 合成 ROS 消息离线自检）；不可注册为默认运行项；停稳快照的 received 为 NUC 收包单调时钟，不代表曝光时刻同步；缺手眼外参/底盘位姿/真实掩膜时不得补伪值',
            example_zh='python3 -m real_io.capture captures/pose_01 --frames 10 --with-arm  # 仅在已启动 CarNav 驱动的 NUC 本地运行',
            extra={
                'observation_source': 'real_online_capture',
                'deployment_node': 'nuc_standalone',
                'hardware_tested': False,
                'standalone_archive': 'generated/real_io/20261222_readonly/real_io_nuc.tar.gz',
            },
        ),
        ModuleOption(
            option_id='real_rgbd_replay',
            category_id='scene_io',
            title_zh='[实机数据回放] 实机 RGB-D 只读回放与相机光学系点云处理',
            summary_zh='服务器端纯 CPU 校验整组实机目录（兼容旧 demo 50 帧纯相机格式与新 nuc_static_v1 含/不含停稳机械臂反馈格式），复用 perception.rgbd.backproject 反投影相机光学系点云并生成统计与能力缺口清单。',
            impl_path='mobile_manipulator/real_io/records.py::{load,summarize} & mobile_manipulator/perception/real/real_replay.py::inspect_real_capture_dir',
            availability='readonly_replay',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='显式传入的实机采集目录（含 frame_*.npz，nuc_static_v1 须含一致的 complete.json）',
            outputs_zh='RealCaptureInspection（整组元数据、原始时间戳/单位/标定/帧身份、机械臂反馈有无、相机光学系点云统计及下游能力缺口判定）',
            env_deps_zh='基础环境（纯 Python 3.10 + NumPy/SciPy，零 ROS/Isaac/Torch/CUDA 依赖）',
            limitations_zh='已在基础环境离线验证 2 组旧 demo 各 50 帧实拍与显式标记的合成 nuc_static_v1 及多类损坏反例；保留相机光学系，缺少标定手眼外参/同步底盘位姿/真实掩膜时明确阻止进入世界系融合、抓姿生成或规划，严禁补单位矩阵/零关节角/仿真真值',
            example_zh='python3 -B -m mobile_manipulator.perception.real_replay <capture_dir> --out-dir <out_dir>',
            extra={
                'observation_source': 'real_data_replay',
                'deployment_node': 'gpu_server_cpu',
                'optical_frame_only': True,
                'verified_scope': '2 legacy 50-frame real captures + explicit synthetic nuc_static_v1 + negative corruption cases; live hardware & world-frame fusion/grasp/planning unverified',
            },
        ),
        ModuleOption(
            option_id='offline_gt_replay_loader',
            category_id='scene_io',
            title_zh='事后离线真值加载器（严禁在线导入）',
            summary_zh='从独立文件 offline_gt_meta.json 与 offline_gt.npz 加载仿真动态目标与邻物真值位姿，仅供离线评测。',
            impl_path='mobile_manipulator/evaluation/replay.py::load_offline_gt_case',
            availability='readonly_replay',
            verification_status='verified_base_env',
            online_safe=False,
            inputs_zh='case_dir（含 offline_gt_meta.json / offline_gt.npz）',
            outputs_zh='OfflineGtCase',
            env_deps_zh='基础环境（纯 NumPy）',
            limitations_zh='严格隔离在 evaluation/ 下，严禁流入任何在线仿真或实机生成器、IK 或规划器',
            example_zh='from mobile_manipulator.evaluation.replay import load_offline_gt_case',
            extra={'observation_source': 'offline_gt_only', 'deployment_node': 'gpu_server_cpu'},
        ),
    ),
    notes_zh='严格区分四类观测来源（sim_online_capture / sim_data_replay / real_online_capture / real_data_replay）与物理隔离的 offline_gt_only；实机采集入口标注 standalone_only 且真机未测，绝不作为默认运行项，严禁为实机补仿真真值、单位矩阵外参或虚构关节角。',
)

__all__ = [
    'ObservationSourceSpec',
    'OBSERVATION_SOURCES',
    'OBSERVATION_SOURCE_IDS',
    'build_constrained_shelf_scene_cfg',
    'build_open_table_scene_cfg',
    'get_scene_cfg',
    'list_scene_presets',
    'SCENE_IO_CATEGORY',
]
