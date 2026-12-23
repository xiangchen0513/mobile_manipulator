"""兼容重导出入口：在线回放已迁至 `perception/online_replay.py`，离线真值加载与多方法重放评测已迁至 `evaluation/replay.py`。

新代码请分别导入：
- 在线路径：`mobile_manipulator.perception.online_replay`（严禁接触离线真值）；
- 离线评测：`mobile_manipulator.evaluation.replay`。
"""
from mobile_manipulator.evaluation.replay import (
    OfflineGtCase,
    load_offline_gt_case,
    replay_case_methods,
    save_observation_case,
)
from mobile_manipulator.perception.online_replay import (
    CAMERA_FRAME_CONVENTION,
    DEPTH_UNIT,
    OnlineReplayCase,
    REPLAY_SCHEMA_VERSION,
    SavedViewFrame,
    build_fusion_and_obs_from_replay,
    load_online_observation_case,
    save_online_observation_case,
)

__all__ = [
    'CAMERA_FRAME_CONVENTION',
    'DEPTH_UNIT',
    'OfflineGtCase',
    'OnlineReplayCase',
    'REPLAY_SCHEMA_VERSION',
    'SavedViewFrame',
    'build_fusion_and_obs_from_replay',
    'load_offline_gt_case',
    'load_online_observation_case',
    'replay_case_methods',
    'save_observation_case',
    'save_online_observation_case',
]
