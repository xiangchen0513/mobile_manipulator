"""特权评价出口：绝不把这里的物体真值传回感知估计。"""
import numpy as np
from scipy.spatial.transform import Rotation


def object_states(runtime):
    return {name: obj.data.root_state_w[0, :7].detach().cpu().numpy().copy()
            for name, obj in (('target', runtime.scene.target), ('obstacle', runtime.scene.occluder)) if obj is not None}


def displacement(initial, current):
    result = {}
    for name, state in current.items():
        a, b = initial[name], state
        rot = Rotation.from_quat(a[[4, 5, 6, 3]]).inv() * Rotation.from_quat(b[[4, 5, 6, 3]])
        result[name] = dict(translation_m=float(np.linalg.norm(b[:3]-a[:3])), rotation_rad=float(rot.magnitude()))
    return result


def evaluate_geometry(geometry, target_state):
    truth = target_state[:3]
    return dict(true_center_m=truth.tolist(), visible_centroid_error_m=(
        float(np.linalg.norm(np.asarray(geometry['visible_centroid_m'])-truth)) if geometry['valid'] else None),
        meaning='visible-surface centroid bias relative to true centre, NOT a grasp-centre accuracy claim')
