"""本地合成 ROS 消息自检。没有 ROS 初始化、DDS 通信或设备访问。"""
import json
from pathlib import Path
import tempfile
import time
import unittest

import message_filters
import numpy as np
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from .capture import StaticCapture, STREAMS
from .records import load, stationary_feedback, summarize


def info():
    msg = CameraInfo(width=2, height=1, distortion_model='plumb_bob', d=[0.]*5)
    msg.header.frame_id = 'camera_color_optical_frame'
    msg.header.stamp.sec = 10
    msg.k = np.array([610., 0., 1., 0., 610., 0., 0., 0., 1.])
    msg.r = np.eye(3).flatten()
    msg.p = np.column_stack((msg.k.reshape(3,3), np.zeros(3))).flatten()
    return msg


def images():
    rgb = Image(header=info().header, width=2, height=1, encoding='bgr8', step=8,
                data=bytes([1, 2, 3, 4, 5, 6, 0, 0]))
    depth = Image(header=info().header, width=2, height=1, encoding='16UC1',
                  is_bigendian=1, step=6, data=bytes([3, 232, 0, 0, 0, 0]))
    depth.header.stamp.nanosec = 2_000_000
    return rgb, depth


def status():
    return dict(mock=False, feedback=dict(
        stationary=True, connected=True, received=time.monotonic(),
        error=0, queued=0, joints=[0.1]*6, pose_mm_rad=[0.]*6, tcp_offset_mm_rad=[0.]*6))


class TestReadOnly(unittest.TestCase):
    def test_ros_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            capture = StaticCapture(path, True)
            for stream in STREAMS:
                capture.info(stream, info())
            a, b = message_filters.SimpleFilter(), message_filters.SimpleFilter()
            sync = message_filters.ApproximateTimeSynchronizer([a, b], 10, 0.03)
            sync.registerCallback(capture.pair)
            rgb, depth = images()
            capture.on_status(String(data=json.dumps(status())))
            a.signalMessage(rgb)
            b.signalMessage(depth)
            frame, extra = load(path/'frame_0000.npz')
            self.assertEqual(frame.rgb[0,0].tolist(), [3,2,1])
            np.testing.assert_allclose(frame.depth_m, [[1.,0.]])
            self.assertEqual(extra['arm']['feedback']['joints'], [0.1]*6)
            with self.assertRaises(ValueError):
                summarize(path)
            (path/'complete.json').write_text(json.dumps(dict(
                frames=1, session_id=capture.session, with_arm=True)))
            self.assertEqual(summarize(path)['max_rgb_depth_delta_ms'], 2.)
            with self.assertRaises(ValueError):
                capture.pair(rgb, depth)

    def test_bad_status(self):
        for changes in ({'received':time.monotonic()-1}, {'stationary':False},
                        {'error':1}, {'queued':1}, {'joints':[0.]*5}):
            s = status()
            s['feedback'].update(changes)
            with self.assertRaises(ValueError):
                stationary_feedback(s, time.monotonic_ns())
        with self.assertRaises(ValueError):
            stationary_feedback(dict(status(), mock=True), time.monotonic_ns())

    def test_info_and_sync(self):
        capture = StaticCapture(None, False)
        for stream in STREAMS:
            capture.info(stream, info())
        msg = info()
        msg.d[0] = .1
        with self.assertRaises(ValueError):
            capture.info(STREAMS[0], msg)
        rgb, depth = images()
        depth.header.stamp.nanosec = 40_000_000
        with self.assertRaises(ValueError):
            capture.pair(rgb, depth)


if __name__ == '__main__':
    unittest.main()
