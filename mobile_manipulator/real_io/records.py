"""NPZ 读写。旧 demo 只提供相机帧，新采集可带独立的停稳反馈快照。"""
from dataclasses import fields
import json
from pathlib import Path

import numpy as np

from .frame import RGBDFrame


def stationary_feedback(status, now_ns, *, max_age_ms=100):
    """仅比较同一 NUC 的 monotonic 时钟。时差属于收包诊断，不能当曝光同步。"""
    state = status.get('feedback')
    if status.get('mock') is not False or not state or state.get('connected') is not True:
        raise ValueError('Require connected, non-mock CarNav feedback')
    if state.get('error') != 0 or state.get('queued') != 0 or state.get('stationary') is not True:
        raise ValueError('Arm report contains error, queued command or motion')
    age_ms = (now_ns * 1e-9 - state['received']) * 1000
    if not 0 <= age_ms <= max_age_ms:
        raise ValueError('Stale SDK feedback or different host clock')
    for key in ('joints', 'pose_mm_rad', 'tcp_offset_mm_rad'):
        v = np.asarray(state[key], dtype=float)
        if v.shape != (6,) or not np.isfinite(v).all():
            raise ValueError(f'Invalid {key}')
    return dict(feedback=state, feedback_age_at_pair_ms=age_ms,
                sdk_report_time_basis='NUC monotonic reception, not exposure',
                joint_names=[f'xarm_joint{i}' for i in range(1, 7)], joint_unit='rad')


def save(path, frame, *, camera_info, arm=None):
    frame.validate()
    data = {f.name: getattr(frame, f.name) for f in fields(frame)}
    arrays = {k: v for k, v in data.items() if isinstance(v, np.ndarray)}
    meta = {k: v for k, v in data.items() if k not in arrays}
    extra = dict(schema='nuc_static_v1', camera_info=camera_info, arm=arm)
    with Path(path).open('xb') as out:
        np.savez(out, **arrays, metadata=json.dumps(meta, allow_nan=False),
                 extra=json.dumps(extra, allow_nan=False))


def load(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data['metadata'].item())
        extra = json.loads(data['extra'].item()) if 'extra' in data else None
        frame = RGBDFrame(**meta, **{k: data[k] for k in
                          ('rgb', 'depth_m', 'intrinsics', 'valid_depth_mask')})
    frame.validate()
    if extra is not None:
        if extra['schema'] != 'nuc_static_v1':
            raise ValueError('Unsupported capture schema')
        if extra['arm'] is not None:
            stationary_feedback(dict(mock=False, feedback=extra['arm']['feedback']),
                                frame.received_monotonic_ns)
    return frame, extra


def summarize(directory):
    files = sorted(Path(directory).glob('frame_*.npz'))
    if not files:
        raise ValueError('No frame_*.npz files')
    previous = identity = None
    complete = Path(directory) / 'complete.json'
    valid, skew, ages = [], [], []
    for i, path in enumerate(files):
        if path.stem != f'frame_{i:04d}':
            raise ValueError(f'Gap in frame sequence at {path}')
        f, extra = load(path)
        if i == 0 and (extra is not None or complete.exists()):
            if extra is None or not complete.is_file():
                raise ValueError('Incomplete NUC capture')
            expected = dict(frames=len(files), session_id=f.session_id,
                            with_arm=extra['arm'] is not None)
            if json.loads(complete.read_text()) != expected:
                raise ValueError('NUC session mismatch or missing frames')
        key = (extra is not None, f.session_id, f.calibration_id, f.rgb_frame_id, f.depth_m.shape,
               f.intrinsics.tobytes(), extra is not None and extra['arm'] is not None)
        times = f.rgb_stamp_ns, f.depth_stamp_ns
        if previous and (key != identity or any(a <= b for a, b in zip(times, previous))):
            raise ValueError(f'Changed stream or nonincreasing timestamps at {path}')
        identity, previous = key, times
        valid.append(float(f.valid_depth_mask.mean()))
        skew.append(f.sync_delta_ms)
        if extra and extra['arm']:
            ages.append(extra['arm']['feedback_age_at_pair_ms'])
    return dict(frames=len(files), arm_frames=len(ages), max_feedback_age_ms=max(ages, default=None),
                median_valid_fraction=float(np.median(valid)), max_rgb_depth_delta_ms=max(skew),
                optical_frame=f.rgb_frame_id, calibration_id=f.calibration_id)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    print(json.dumps(summarize(parser.parse_args().directory), indent=2))
