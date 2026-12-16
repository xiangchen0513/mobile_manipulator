"""已采样 RGB-D 数据契约；无 Isaac/ROS 依赖。"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RGBDFrame:
    rgb: np.ndarray                 # H,W,3 uint8，RGB
    depth_m: np.ndarray             # H,W float32，optical Z，米
    valid_depth: np.ndarray         # H,W bool，finite 且 >0
    K: np.ndarray                  # 3,3，当前实际渲染内参
    T_world_optical: np.ndarray    # 4,4，列向量 p_world = T @ p_optical
    timestamp_sim_s: float
    frame_id: int
    reset_generation: int
    camera_epoch: int
    robot_q_at_capture: np.ndarray # 同次采样的实际 rad，非控制目标
    instance_id_mask: np.ndarray | None = None          # 可选 H,W int32（仅 M2B-1 理想掩膜实验启用）
    instance_id_to_labels: dict[int, str] | None = None # id -> USD prim path 映射

    @property
    def key(self):
        return (self.reset_generation, self.camera_epoch, self.frame_id)
