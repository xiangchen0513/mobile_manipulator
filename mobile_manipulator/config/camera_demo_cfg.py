"""腕部 Camera tutorial 的观察姿态；不是机器人 home 或通用安全配置。"""

SIM_DEFAULT_OBSERVATION_JOINT5_DEG = 40.0
REAL_INTRINSICS_OBSERVATION_JOINT5_DEG = 34.0
PROVISIONAL_TARGET_IMAGE_MARGIN_PX = 25.0

OBSERVATION_POSE_NAMES = ('sim-default', 'real-intrinsics')


def resolve_camera_observation_pose(camera_profile, requested=None):
    """profile 默认选择对应姿态；显式 requested 可覆盖。"""
    if requested is None:
        requested = 'real-intrinsics' if camera_profile == 'real_intrinsics' else 'sim-default'
    if requested not in OBSERVATION_POSE_NAMES:
        raise ValueError(f'Unknown camera observation pose {requested!r}')
    joint5 = (REAL_INTRINSICS_OBSERVATION_JOINT5_DEG
              if requested == 'real-intrinsics'
              else SIM_DEFAULT_OBSERVATION_JOINT5_DEG)
    return requested, joint5
