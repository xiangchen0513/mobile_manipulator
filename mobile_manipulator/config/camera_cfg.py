"""C1 engineering defaults, NOT real D435 calibration or common rate limits."""
from dataclasses import dataclass


@dataclass(frozen=True)
class WristCameraConfig:
    parent_path: str = ('/World/Robot/xarm_link6/xarm_link_eef/xarm_camera_link/'
                        'xarm_camera_color_frame/xarm_camera_color_optical_frame')
    mount_body_name: str = 'xarm_link6'
    width: int = 640
    height: int = 480
    update_period: float = 1 / 30
    clipping_range: tuple[float, float] = (.02, 10.)
    focal_length: float = 24.
    horizontal_aperture: float = 36.
    # Relative to EXISTING color optical frame; no guessed wrist mounting pose.
    offset_position: tuple[float, float, float] = (0., 0., 0.)
    offset_quaternion_wxyz: tuple[float, float, float, float] = (1., 0., 0., 0.)
    convention: str = 'ros'  # +x right, +y down, +z forward
    depth_type: str = 'distance_to_image_plane'
    depth_clipping_behavior: str = 'none'  # retain no-hit/+far inf, never invent zero depth

    @property
    def prim_path(self):
        return self.parent_path + '/WristCamera'


WRIST_CAMERA_CFG = WristCameraConfig()
