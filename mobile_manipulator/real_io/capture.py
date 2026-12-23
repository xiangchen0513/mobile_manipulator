"""仅在 NUC 本地订阅已运行的 CarNav 相机与可选机械臂状态。一次采集一个静止视角。"""
import argparse
import json
from pathlib import Path
import time
import uuid

from .camera import calibration_from_info, check_calibration_pair, make_frame, stamp_ns
from .records import save, stationary_feedback

ROOT = '/camera/camera/'
STREAMS = ('color', 'aligned_depth_to_color')


class StaticCapture:
    def __init__(self, path, with_arm):
        self.path, self.with_arm = path, with_arm
        self.session = uuid.uuid4().hex
        self.infos = {}
        self.status = None
        self.count = 0
        self.previous = (0, 0)
        self.waiting = 'waiting for synchronized images and CameraInfo'

    def info(self, name, msg):
        value = calibration_from_info(msg, 'camera_color_optical_frame')
        if name in self.infos and value.signature != self.infos[name].signature:
            raise ValueError('Calibration changed during capture')
        self.infos[name] = value

    def on_status(self, msg):
        self.status = json.loads(msg.data)

    def pair(self, rgb, depth):
        now = time.monotonic_ns()
        if len(self.infos) < 2:
            return
        a, b = (self.infos[k] for k in STREAMS)
        check_calibration_pair(a, b)
        stamps = stamp_ns(rgb), stamp_ns(depth)
        if any(t <= prev for t, prev in zip(stamps, self.previous)):
            raise ValueError('Duplicate or reversed source time')
        if abs(stamps[0]-stamps[1]) > 30_000_000:
            raise ValueError('RGB/depth difference above 30 ms')
        arm = None
        if self.with_arm:
            try:
                arm = stationary_feedback(self.status or {}, now)
            except ValueError as exc:
                if self.count:
                    raise
                self.waiting = str(exc)
                return
        frame = make_frame(rgb, depth, a, depth_min=0, depth_max=float('inf'),
                           session_id=self.session, calibration_id=f'{a.signature}:{b.signature}',
                           received_ns=now)
        save(self.path / f'frame_{self.count:04d}.npz', frame, arm=arm,
             camera_info={k: v.report for k, v in self.infos.items()})
        self.count += 1
        self.previous = stamps
        self.waiting = 'no further synchronized images'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New directory for one fixed viewpoint')
    parser.add_argument('--with-arm', action='store_true', help='Require real stationary CarNav feedback')
    parser.add_argument('--frames', type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.frames <= 100:
        parser.error('Choose 1 to 100 frames for a single static view')
    import message_filters
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import String

    args.output.mkdir(parents=True, exist_ok=False)
    capture = StaticCapture(args.output, args.with_arm)
    rclpy.init(args=[])
    node = rclpy.create_node('research_static_capture', start_parameter_services=False)
    try:
        if args.with_arm:
            node.create_subscription(String, '/arm/teleop/status', capture.on_status, 1)
        images = []
        for name in STREAMS:
            base = ROOT + name
            node.create_subscription(CameraInfo, base+'/camera_info',
                                     lambda msg, k=name: capture.info(k, msg), qos_profile_sensor_data)
            images.append(message_filters.Subscriber(node, Image, base+'/image_raw',
                                                     qos_profile=qos_profile_sensor_data))
        sync = message_filters.ApproximateTimeSynchronizer(images, queue_size=10, slop=0.03)
        sync.registerCallback(capture.pair)
        deadline = time.monotonic() + 30
        while capture.count < args.frames:
            if time.monotonic() > deadline:
                raise TimeoutError(f'Incomplete ({capture.count}/{args.frames}): {capture.waiting}')
            rclpy.spin_once(node, timeout_sec=0.2)
        (args.output/'complete.json').write_text(json.dumps(dict(
            frames=capture.count, session_id=capture.session, with_arm=args.with_arm)))
        print(f'Saved {capture.count} frames in {args.output}')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
