"""Planar-control telemetry; targets are pre-solver, actual velocities are post-solver."""
import numpy as np
from scipy.spatial.transform import Rotation
from tests.support.beta1_metrics import WHEELS


def summarize(data, dt, frames, q_home, settling=False):
    root = data['root_pose_wxyz']
    rot = Rotation.from_quat(root[:, [4, 5, 6, 3]])
    rpy = np.unwrap(rot.as_euler('xyz'), axis=0)
    actual = data['runtime_root_velocity']
    yaw = rpy[1:, 2]
    body_actual = np.column_stack((np.cos(yaw)*actual[:, 0]+np.sin(yaw)*actual[:, 1],
                                  -np.sin(yaw)*actual[:, 0]+np.cos(yaw)*actual[:, 1], actual[:, 5]))
    bottom = []
    mats = rot.as_matrix()
    for w in WHEELS:
        f = frames[w]['merged_transform']; qw, qx, qy, qz = f['quaternion_wxyz']
        axis = Rotation.from_quat([qx, qy, qz, qw]).apply([0, 1, 0])
        az = mats[:, 2, :] @ axis
        z = root[:, 2] + mats[:, 2, :] @ np.asarray(f['translation'])
        bottom.append(z-.021*np.abs(az)-.0753*np.sqrt(np.maximum(0, 1-az**2)))
    bottom = np.asarray(bottom).T
    contact = data['wheel_contact']
    skip = min(60, max(0, len(actual)-1)) if settling else 0
    tail = slice(-min(120, len(actual)), None)
    deviation = np.abs(data['arm_q']-q_home)
    preserved_error = np.max(np.abs(data['written_root_velocity'][:, 2:5]-data['before_root_velocity'][:, 2:5]), axis=0)
    xyz_delta = root[-1, :3]-root[0, :3]
    yaw0 = rpy[0, 2]
    body_displacement = [np.cos(yaw0)*xyz_delta[0]+np.sin(yaw0)*xyz_delta[1],
                         -np.sin(yaw0)*xyz_delta[0]+np.cos(yaw0)*xyz_delta[1]]
    flags = dict(
        nan_inf=not all(np.isfinite(a).all() for a in data.values()),
        tipped=bool(np.abs(rpy[:, :2]).max() > np.deg2rad(45)),
        large_roll_pitch=bool(np.abs(rpy[:, :2]).max() > np.deg2rad(10)),
        ground_penetration=bool(bottom.min() < -.02),
        persistent_bouncing=bool(np.ptp(root[-min(121, len(root)):, 2]) > .02),
        flying=bool(root[-1, 2] > .15),
        arm_hold_failed=bool(deviation.max() > np.deg2rad(5)),
        nonplanar_velocity_overwritten=bool(preserved_error.max() != 0),
    )
    support = bool(np.all(contact[tail].mean(axis=0) > .8) and bottom[-1].max() < .01)
    result = dict(
        steps=len(actual), duration_s=len(actual)*dt, dt_s=dt,
        initial_root_xyz=root[0, :3].tolist(), final_root_xyz=root[-1, :3].tolist(),
        displacement_world_m=xyz_delta.tolist(), displacement_initial_body_xy_m=body_displacement,
        initial_rpy_deg=np.rad2deg(rpy[0]).tolist(), final_rpy_deg=np.rad2deg(rpy[-1]).tolist(),
        yaw_change_rad=float(rpy[-1, 2]-rpy[0, 2]),
        xy_displacement_m=float(np.linalg.norm(xyz_delta[:2])),
        max_abs_roll_deg=float(np.rad2deg(np.abs(rpy[:, 0]).max())),
        max_abs_pitch_deg=float(np.rad2deg(np.abs(rpy[:, 1]).max())),
        max_root_z_deviation_m=float(np.abs(root[:, 2]-root[0, 2]).max()),
        last_1s_z_range_m=float(np.ptp(root[-min(121, len(root)):, 2])),
        last_1s_xy_displacement_m=float(np.linalg.norm(root[-1, :2]-root[-min(121, len(root)), :2])),
        minimum_wheel_bottom_z_m=float(bottom.min()),
        wheel_names=list(WHEELS), wheel_contact_fraction=contact[skip:].mean(axis=0).tolist(),
        last_1s_wheel_contact_fraction=contact[tail].mean(axis=0).tolist(), wheel_support=support,
        arm_max_deviation_deg=np.rad2deg(deviation.max(axis=0)).tolist(),
        mean_actual_body_planar_velocity=body_actual.mean(axis=0).tolist(),
        mean_actual_world_root_velocity=actual.mean(axis=0).tolist(),
        mean_target_world=data['target_world'].mean(axis=0).tolist(),
        last_1s_mean_body_planar_velocity=body_actual[tail].mean(axis=0).tolist(),
        post_solver_body_velocity_std=body_actual[tail].std(axis=0).tolist(),
        max_preserved_component_error=preserved_error.tolist(),
        max_abs_before_vz_wx_wy=np.abs(data['before_root_velocity'][:, 2:5]).max(axis=0).tolist(),
        max_abs_after_vz_wx_wy=np.abs(actual[:, 2:5]).max(axis=0).tolist(),
        flags=flags, physical_pass=bool(not any(flags.values()) and support),
        velocity_reference='Root COM world velocity; pose is root link/actor. Samples taken after each physics solve.',
        sampling='root_pose/rpy/arm_q have N+1 samples; other arrays have N pre-write/post-step paired samples.',
    )
    data['rpy_rad'] = rpy
    data['actual_body_planar_velocity'] = body_actual
    data['wheel_bottom_z'] = bottom
    return result
