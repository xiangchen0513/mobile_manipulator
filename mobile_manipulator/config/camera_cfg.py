"""腕部 Camera profile 与仿真参数的唯一配置入口。"""
from .yaml_loader import yaml_defaults, positive_fields, load_values
from dataclasses import dataclass, replace
import math


SIM_DEFAULT = 'sim_default'
REAL_INTRINSICS = 'real_intrinsics'
REAL_EXTRINSICS_CANDIDATE = 'real_extrinsics_candidate'
CAMERA_PROFILE_NAMES = (SIM_DEFAULT, REAL_INTRINSICS, REAL_EXTRINSICS_CANDIDATE)

_CALIBRATION = load_values('camera.yaml', {
    'REAL_D435_INTRINSICS': tuple[float, float, float, float, float, float, float, float, float],
    'REAL_D435_DISTORTION_COEFFICIENTS': tuple[float, float, float, float, float],
    'REAL_T_GRIPPER_CAMERA': tuple[float, float, float, float, float, float, float, float,
                                   float, float, float, float, float, float, float, float],
}, section='calibration', sections=('sensor', 'calibration'))
REAL_D435_INTRINSICS = _CALIBRATION['REAL_D435_INTRINSICS']
REAL_D435_DISTORTION_COEFFICIENTS = _CALIBRATION['REAL_D435_DISTORTION_COEFFICIENTS']
REAL_T_GRIPPER_CAMERA = _CALIBRATION['REAL_T_GRIPPER_CAMERA']
# Provenance only: profiles use the constants above, never read this host path.
REAL_CALIBRATION_SOURCE = 'CarNav/src/mission/config/camera_config.yaml'


@dataclass(frozen=True)
@yaml_defaults('camera.yaml', section='sensor', sections=('sensor', 'calibration'))
class WristCameraConfig:
    profile: str = SIM_DEFAULT
    enable_camera_preview: bool
    calibration_source: str | None = None
    # 传感器挂到模型中已有的 optical frame；安装外参由模型层级定义。
    parent_path: str = ('/World/Robot/xarm_link6/xarm_link_eef/xarm_camera_link/'
                        'xarm_camera_color_frame/xarm_camera_color_optical_frame')
    mount_body_name: str = 'xarm_link6'

    # 仿真图像与采样频率（PROVISIONAL SIM CONFIG）。
    width: int
    height: int
    update_period: float
    clipping_range: tuple[float, float]

    # USD pinhole optics；Camera API 由此生成仿真 K，不代表 D435 标定值。
    focal_length: float
    horizontal_aperture: float
    # 可选 row-major 3×3 calibrated K；None 时使用上面的 provisional optics。
    # Isaac 当前只精确表示方形像素、居中主点，限制见 Camera 文档。
    intrinsics_override: tuple[float, ...] | None = None
    distortion_coefficients: tuple[float, ...] | None = None
    # Candidate profile 中此变换为 T_gripper_camera，由 runtime 映射到 xarm_link6。
    calibration_gripper_frame: str | None = None
    T_gripper_camera: tuple[float, ...] | None = None

    # Sensor offset 相对已有 optical frame；不重复维护固定 wrist 外参。
    offset_position: tuple[float, float, float]
    offset_quaternion_wxyz: tuple[float, float, float, float]

    # Isaac Lab offset convention；ROS optical axes 为 +x right, +y down, +z forward。
    convention: str = 'ros'

    # 输出语义固定为米制 optical Z-depth；no-hit/far Inf 保留在 raw 输出。
    depth_type: str = 'distance_to_image_plane'
    depth_clipping_behavior: str = 'none'
    # 可选附加 Replicator 输出（默认空，不影响 M0；M2B-1 可按需启用 instance_id_segmentation_fast）
    extra_data_types: tuple[str, ...] = ()

    def __post_init__(self):
        positive_fields(self, 'width', 'height', 'focal_length', 'horizontal_aperture')
        positive_fields(self, 'update_period', allow_zero=True)  # Isaac: 0 表示每个仿真步更新。
        if not 0 < self.clipping_range[0] < self.clipping_range[1]:
            raise ValueError('clipping_range 必须满足 0 < near < far（m）')
        if not math.isclose(sum(q*q for q in self.offset_quaternion_wxyz), 1., abs_tol=1e-6):
            raise ValueError('offset_quaternion_wxyz 必须为单位四元数')
        if self.profile not in CAMERA_PROFILE_NAMES:
            raise ValueError(f'Unknown Camera profile: {self.profile}')
        if self.intrinsics_override is not None:
            k = self.intrinsics_override
            if (len(k) != 9 or not all(math.isfinite(v) for v in k)
                    or k[0] <= 0 or k[4] <= 0 or abs(k[8] - 1.) > 1e-9
                    or any(abs(k[i]) > 1e-9 for i in (1, 3, 6, 7))):
                raise ValueError('intrinsics_override must be a finite row-major pinhole 3x3 K')
        if self.T_gripper_camera is not None and len(self.T_gripper_camera) != 16:
            raise ValueError('T_gripper_camera must contain 16 row-major values')
        if self.T_gripper_camera is not None and self.T_gripper_camera[12:] != (0., 0., 0., 1.):
            raise ValueError('T_gripper_camera 最后一行必须为 [0,0,0,1]')

    @property
    def resolution(self):
        return self.width, self.height

    @property
    def requested_intrinsics(self):
        if self.intrinsics_override is not None:
            k = self.intrinsics_override
            return ((k[0], k[1], k[2]), (k[3], k[4], k[5]), (k[6], k[7], k[8]))
        focal_x = self.width * self.focal_length / self.horizontal_aperture
        return ((focal_x, 0., self.width / 2),
                (0., focal_x, self.height / 2),
                (0., 0., 1.))

    @property
    def prim_path(self):
        return self.parent_path + '/WristCamera'


WRIST_CAMERA_CFG = WristCameraConfig()


def get_wrist_camera_config(profile: str = SIM_DEFAULT, enable_camera_preview: bool | None = None):
    """返回指定 profile；CLI preview 只覆盖此副本，不改变公共配置对象。"""
    if profile == SIM_DEFAULT:
        cfg = WRIST_CAMERA_CFG
    elif profile == REAL_INTRINSICS:
        cfg = replace(
            WRIST_CAMERA_CFG,
            profile=REAL_INTRINSICS,
            calibration_source=REAL_CALIBRATION_SOURCE,
            intrinsics_override=REAL_D435_INTRINSICS,
            distortion_coefficients=REAL_D435_DISTORTION_COEFFICIENTS,
        )
    elif profile == REAL_EXTRINSICS_CANDIDATE:
        cfg = replace(
            WRIST_CAMERA_CFG,
            profile=REAL_EXTRINSICS_CANDIDATE,
            parent_path='/World/Robot/xarm_link6',
            calibration_source=REAL_CALIBRATION_SOURCE,
            intrinsics_override=REAL_D435_INTRINSICS,
            distortion_coefficients=REAL_D435_DISTORTION_COEFFICIENTS,
            calibration_gripper_frame='xarm_link_tcp',
            T_gripper_camera=REAL_T_GRIPPER_CAMERA,
        )
    else:
        raise ValueError(f'Unknown Camera profile {profile!r}; choose one of {CAMERA_PROFILE_NAMES}')
    if enable_camera_preview is not None:
        cfg = replace(cfg, enable_camera_preview=bool(enable_camera_preview))
    return cfg


# 导入时也验证未选中的标定段；错误标定不能被 sim_default 掩盖。
for _profile in (REAL_INTRINSICS, REAL_EXTRINSICS_CANDIDATE):
    get_wrist_camera_config(_profile)
