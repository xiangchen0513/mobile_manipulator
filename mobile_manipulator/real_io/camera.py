"""从 curobo_mapping_demo/ros_adapter 提取的纯 CPU 解码与双 CameraInfo 核验。"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import TYPE_CHECKING

import numpy as np

from .frame import RGBDFrame

if TYPE_CHECKING:
    from sensor_msgs.msg import CameraInfo, Image


def stamp_ns(msg: Image | CameraInfo) -> int:
    stamp = msg.header.stamp
    if stamp.sec < 0 or not 0 <= stamp.nanosec < 1_000_000_000:
        raise ValueError("Malformed source timestamp")
    value = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
    if value <= 0:
        raise ValueError("Missing/zero source timestamp")
    return value


def decode_image(msg: Image) -> np.ndarray:
    """Copy pixels into native-endian contiguous storage, respecting row padding."""
    formats = {"rgb8": (np.dtype("u1"), 3), "bgr8": (np.dtype("u1"), 3),
               "16UC1": (np.dtype(">u2" if msg.is_bigendian else "<u2"), 1)}
    if msg.encoding not in formats:
        raise ValueError(f"Unsupported encoding: {msg.encoding}")
    if msg.is_bigendian not in (0, 1):
        raise ValueError("is_bigendian must be 0 or 1")
    dtype, channels = formats[msg.encoding]
    h, w, step = int(msg.height), int(msg.width), int(msg.step)
    pixel_bytes = dtype.itemsize * channels
    if h <= 0 or w <= 0 or step < w * pixel_bytes:
        raise ValueError("Invalid dimensions or row step")
    buffer = memoryview(msg.data)
    if buffer.nbytes != h * step:
        raise ValueError(f"Image buffer has {buffer.nbytes} bytes; expected {h * step}")
    shape = (h, w, channels) if channels > 1 else (h, w)
    strides = (step, pixel_bytes, dtype.itemsize) if channels > 1 else (step, pixel_bytes)
    pixels = np.ndarray(shape, dtype=dtype, buffer=buffer, strides=strides)
    if msg.encoding == "bgr8":
        pixels = pixels[..., ::-1]
    return np.array(pixels, dtype=dtype.newbyteorder("="), order="C", copy=True)


@dataclass(frozen=True)
class Calibration:
    width: int
    height: int
    frame_id: str
    k: np.ndarray
    signature: str
    report: dict


def calibration_from_info(msg: CameraInfo, expected_frame: str) -> Calibration:
    """Accept only confirmed undistorted full-resolution pinhole geometry.

    Raw distorted images need joint RGB/depth rectification, which is outside
    this first adapter. No silent D removal or substitution of P for K.
    """
    report = camera_info_report(msg)
    k = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
    r = np.asarray(msg.r, dtype=np.float64).reshape(3, 3)
    p = np.asarray(msg.p, dtype=np.float64).reshape(3, 4)
    d = np.asarray(msg.d, dtype=np.float64)
    if msg.width <= 0 or msg.height <= 0 or msg.header.frame_id != expected_frame:
        raise ValueError("CameraInfo dimensions or optical frame do not match configuration")
    if not all(np.isfinite(a).all() for a in (k, r, p, d)):
        raise ValueError("CameraInfo contains nonfinite values")
    expected_d = {"": (0,), "plumb_bob": (5,), "rational_polynomial": (8,)}
    if msg.distortion_model not in expected_d or len(d) not in expected_d[msg.distortion_model]:
        raise ValueError(f"Unsupported/unconfirmed distortion model: {msg.distortion_model!r}, D size={len(d)}")
    if np.any(d != 0):
        raise ValueError("Nonzero distortion D: aligned RGB-D is not confirmed pinhole; joint rectification required")
    if (k[0, 0] <= 0 or k[1, 1] <= 0 or k[0, 1] != 0 or k[1, 0] != 0
            or not np.allclose(k[2], [0, 0, 1], rtol=0, atol=1e-8)):
        raise ValueError("Invalid CameraInfo K")
    if (not np.allclose(r, np.eye(3), rtol=0, atol=1e-6)
            or not np.allclose(p[:, :3], k, rtol=1e-6, atol=1e-5)
            or np.any(p[:, 3] != 0)):
        raise ValueError("R/P do not describe the same undistorted pinhole image as K")
    roi = msg.roi
    full_roi = (roi.x_offset == 0 and roi.y_offset == 0 and not roi.do_rectify
                and (roi.width, roi.height) in ((0, 0), (msg.width, msg.height)))
    if msg.binning_x not in (0, 1) or msg.binning_y not in (0, 1) or not full_roi:
        raise ValueError("ROI/binning requires explicit intrinsic adjustment; unsupported in this stage")
    # Acquisition time changes each message; geometry identity must not.
    geometry = {key: value for key, value in report.items() if key != "stamp_ns"}
    signature = hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest()[:16]
    return Calibration(msg.width, msg.height, msg.header.frame_id,
                       np.array(k, dtype=np.float32, order="C"), signature, report)


def camera_info_report(msg: CameraInfo) -> dict:
    """Expose the original parameters even when validation rejects them."""
    return {
        "stamp_ns": int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec),
        "frame_id": msg.header.frame_id, "width": msg.width, "height": msg.height,
        "distortion_model": msg.distortion_model,
        "D": list(msg.d), "K": np.asarray(msg.k).tolist(),
        "R": np.asarray(msg.r).tolist(), "P": np.asarray(msg.p).tolist(),
        "binning": [msg.binning_x, msg.binning_y],
        "roi": {name: getattr(msg.roi, name) for name in
                ("x_offset", "y_offset", "width", "height", "do_rectify")},
    }


def check_calibration_pair(rgb: Calibration, depth: Calibration) -> None:
    if ((rgb.width, rgb.height, rgb.frame_id) != (depth.width, depth.height, depth.frame_id)
            or not np.allclose(rgb.k, depth.k, rtol=1e-6, atol=1e-5)):
        raise ValueError("RGB and aligned-depth CameraInfo geometry differs")


def make_frame(rgb: Image, depth: Image, calibration: Calibration, *,
               depth_min: float, depth_max: float, session_id: str,
               calibration_id: str, received_ns: int) -> RGBDFrame:
    """Decode one synchronized pair into the common CPU contract."""
    if rgb.encoding not in ("rgb8", "bgr8") or depth.encoding != "16UC1":
        raise ValueError("Expected rgb8/bgr8 color and millimetre 16UC1 aligned depth")
    for msg in (rgb, depth):
        if ((msg.width, msg.height) != (calibration.width, calibration.height)
                or msg.header.frame_id != calibration.frame_id):
            raise ValueError("Image dimensions/frame_id differ from CameraInfo")
    color = decode_image(rgb)
    depth_m = decode_image(depth).astype(np.float32) * np.float32(0.001)
    valid = np.isfinite(depth_m) & (depth_m >= depth_min) & (depth_m <= depth_max) & (depth_m > 0)
    depth_m[~valid] = 0
    frame = RGBDFrame(color, depth_m, calibration.k.copy(), valid,
                      stamp_ns(rgb), stamp_ns(depth), rgb.header.frame_id, depth.header.frame_id,
                      received_ns, calibration_id, session_id)
    frame.validate()
    return frame
