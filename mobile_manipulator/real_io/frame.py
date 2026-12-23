# Migrated from curobo_mapping_demo/rgbd_mapping/frame.py (2026-12-22).
"""ROS/cuRobo-independent, owned NumPy frame data in optical coordinates."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RGBDFrame:
    """One aligned pair. Consumers must treat the owned arrays as read-only.

    Depth is optical-axis Z in metres. Pixel coordinates use the source K,
    without an extra half-pixel offset. Source timestamps remain integer ns.
    """

    rgb: np.ndarray                  # uint8 [H,W,3], RGB, 0..255
    depth_m: np.ndarray              # float32 [H,W], invalid pixels are zero
    intrinsics: np.ndarray           # float32 [3,3], source pinhole K
    valid_depth_mask: np.ndarray     # bool [H,W]
    rgb_stamp_ns: int
    depth_stamp_ns: int
    rgb_frame_id: str
    depth_frame_id: str
    received_monotonic_ns: int
    calibration_id: str
    session_id: str

    @property
    def sync_delta_ms(self) -> float:
        return abs(self.rgb_stamp_ns - self.depth_stamp_ns) / 1e6

    def validate(self) -> None:
        """Check the adapter boundary before creating any CUDA tensors."""
        h, w = self.depth_m.shape if self.depth_m.ndim == 2 else (0, 0)
        expected = (
            (self.rgb, (h, w, 3), np.dtype("uint8")),
            (self.depth_m, (h, w), np.dtype("float32")),
            (self.intrinsics, (3, 3), np.dtype("float32")),
            (self.valid_depth_mask, (h, w), np.dtype("bool")),
        )
        if h <= 0 or w <= 0:
            raise ValueError("Depth must be a nonempty HxW image")
        for array, shape, dtype in expected:
            if array.shape != shape or array.dtype != dtype or not array.flags.c_contiguous:
                raise ValueError(f"Expected contiguous {dtype} {shape}, got {array.dtype} {array.shape}")
        if not np.isfinite(self.depth_m).all() or (self.depth_m < 0).any():
            raise ValueError("Depth must be finite and nonnegative")
        if not np.array_equal(self.valid_depth_mask, self.depth_m > 0):
            raise ValueError("Depth mask must identify exactly the positive depth pixels")
        k = self.intrinsics
        if (not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
                or not np.allclose(k[2], [0, 0, 1])
                or k[0, 1] != 0 or k[1, 0] != 0):
            raise ValueError("Invalid pinhole intrinsics")
        if not self.rgb_frame_id or self.rgb_frame_id != self.depth_frame_id:
            raise ValueError("RGB and aligned depth must share an optical frame")
        if any(type(value) is not int or value <= 0 for value in
               (self.rgb_stamp_ns, self.depth_stamp_ns, self.received_monotonic_ns)):
            raise ValueError("Source timestamps must be positive integer nanoseconds")
        if not self.session_id or not self.calibration_id:
            raise ValueError("Frame requires session and calibration identities")
