"""Offline metrics for beta1; angles in rad unless a field explicitly says deg."""
from collections import Counter
import re
import numpy as np
from scipy.spatial.transform import Rotation

WHEELS = ('front_left_link', 'front_right_link', 'back_left_link', 'back_right_link')


def log_diagnostics(path):
    lines = path.read_text(errors='replace').splitlines() if path.exists() else []
    # Exclude our JSON summaries, which quote earlier errors verbatim.
    logged = [s for s in lines if re.match(r'^\d{4}-\d{2}-\d{2} .*?\[', s)]
    errors = [s for s in logged if '[Error]' in s or '[Fatal]' in s]
    physics = [s for s in errors if any(k in s.lower() for k in
               ('physx', 'physics', 'articulation', 'solver', 'invalid transform'))]
    suspicious = [s for s in logged if any(k in s.lower() for k in
                  ('invalid transform', 'contact solver error', 'articulation error'))]
    warnings = [s for s in logged if '[Warning]' in s]
    return dict(physx_errors=physics, invalid_physics_lines=suspicious,
                other_errors=[s for s in errors if s not in physics],
                actuator_warnings=[s for s in warnings if 'actuator' in s.lower()],
                joint_limit_warnings=[s for s in warnings if 'limit' in s.lower() and 'joint' in s.lower()],
                physx_warnings=dict(Counter(s.split('[omni.physx.plugin]', 1)[-1].strip()
                                           for s in warnings if '[omni.physx.plugin]' in s)))


def summarize(q, dq, root, target, names, limits, dt, frames, contacts, hold=False, previous_target=None):
    rotations = Rotation.from_quat(root[:, [4, 5, 6, 3]])  # Lab root: xyz + wxyz
    rpy = rotations.as_euler('xyz', degrees=True)
    errors = np.abs(q - target)
    tail = slice(-min(121, len(q)), None)  # last 1 s, independent of the commanded step
    rows = []
    tolerance = np.deg2rad(1.0)
    for i, name in enumerate(names):
        distance = target[i] - (previous_target[i] if previous_target is not None else q[0, i])
        overshoot = (np.maximum((q[:, i]-target[i])*np.sign(distance), 0).max()
                     if abs(distance) > 1e-5 else None)
        outside = np.flatnonzero(errors[:, i] > tolerance)
        settled_at = int(outside[-1]+1) if len(outside) else 0
        # Must remain within tolerance for at least the final 0.5 s.
        settling = settled_at * dt if settled_at <= len(q)-1-round(.5/dt) else None
        rows.append(dict(name=name, target_rad=float(target[i]), initial_rad=float(q[0, i]), command_delta_rad=float(distance),
                         final_rad=float(q[-1, i]), final_absolute_error_rad=float(errors[-1, i]),
                         maximum_absolute_error_rad=float(errors[:, i].max()),
                         maximum_deviation_from_initial_rad=float(np.abs(q[:, i]-q[0, i]).max()),
                         steady_state_mean_absolute_error_rad=float(errors[tail, i].mean()),
                         last_1s_position_range_rad=float(np.ptp(q[tail, i])),
                         max_overshoot_rad=float(overshoot) if overshoot is not None else None,
                         max_abs_velocity_rad_s=float(np.abs(dq[:, i]).max()),
                         raw_physx_joint_vel=dict(max_abs_rad_s=float(np.abs(dq[:, i]).max()),
                                                  last_1s_mean_rad_s=float(dq[tail, i].mean()),
                                                  role='raw solver state; not a static/settling gate'),
                         settling_time_s=settling))
    mats = rotations.as_matrix()
    bottoms = []
    for name in WHEELS:
        f = frames[name]['merged_transform']
        qw, qx, qy, qz = f['quaternion_wxyz']
        axis = Rotation.from_quat([qx, qy, qz, qw]).apply([0, 1, 0])
        az = mats[:, 2, :] @ axis
        centers = root[:, 2] + mats[:, 2, :] @ np.asarray(f['translation'])
        bottoms.append(centers - .021*np.abs(az) - .0753*np.sqrt(np.maximum(0, 1-az**2)))
    bottom = np.asarray(bottoms).T
    displacement = float(np.linalg.norm(root[-1, :2]-root[0, :2]))
    rotation_tail = np.rad2deg((rotations[-min(121, len(q))].inv()*rotations[-1]).magnitude())
    flags = dict(
        nan_inf=not bool(all(np.isfinite(a).all() for a in (q, dq, root))),
        tipped=bool(np.abs(rpy[:, :2]).max() > 45),
        sustained_translation=bool(np.linalg.norm(root[-1, :2]-root[tail][0, :2]) > .02),
        sustained_rotation=bool(rotation_tail > 3),
        persistent_bouncing=bool(np.ptp(root[tail, 2]) > .02),
        ground_penetration=bool(bottom.min() < -.02),
        joint_limit_violation=bool(((q < limits[:, 0]-.002) | (q > limits[:, 1]+.002)).any()),
        flying=bool(root[-1, 2] > .15),
    )
    active = np.asarray(contacts, dtype=bool)
    contact_tail_fraction = active[tail].mean(axis=0)
    # Allow brief wheel unloading, but require all four wheels to regain support in the last second.
    wheel_support = bool(np.all(contact_tail_fraction > .5) and bottom[-1].max() < .01)
    max_dev = float(np.max(np.abs(q-q[0])))
    tracking_pass = bool(max_dev < np.deg2rad(5)) if hold else bool(
        errors[tail].mean(axis=0).max() < .04 and errors[-1].max() < .05
        and np.ptp(q[tail], axis=0).max() < .04)
    return dict(
        steps=len(q)-1, dt_s=dt, duration_s=(len(q)-1)*dt,
        joints=rows, initial_root_xyz=root[0, :3].tolist(), final_root_xyz=root[-1, :3].tolist(),
        initial_root_quaternion_wxyz=root[0, 3:].tolist(), final_root_quaternion_wxyz=root[-1, 3:].tolist(),
        initial_rpy_deg=rpy[0].tolist(), final_rpy_deg=rpy[-1].tolist(),
        max_abs_roll_deg=float(np.abs(rpy[:, 0]).max()), max_abs_pitch_deg=float(np.abs(rpy[:, 1]).max()),
        max_root_z_deviation_m=float(np.abs(root[:, 2]-root[0, 2]).max()), final_xy_drift_m=displacement,
        last_1s_xy_drift_m=float(np.linalg.norm(root[-1, :2]-root[tail][0, :2])),
        last_1s_rotation_deg=float(rotation_tail), last_1s_z_range_m=float(np.ptp(root[tail, 2])),
        minimum_wheel_bottom_z_m=float(bottom.min()), final_wheel_bottom_z_m=bottom[-1].tolist(),
        wheel_names=list(WHEELS), last_1s_wheel_contact_fraction=contact_tail_fraction.tolist(),
        wheel_support=wheel_support, flags=flags, tracking_pass=tracking_pass,
        max_joint_deviation_rad=max_dev, kinematic_pass=bool(not any(flags.values()) and wheel_support and tracking_pass),
        metric_definitions=dict(steady_state='mean absolute error over last 1 s',
                                settling='within 1 deg for the rest of the phase, including at least final 0.5 s; null means not settled',
                                velocity='max_abs_velocity_rad_s is a legacy alias of raw_physx_joint_vel.max_abs_rad_s; NOT position-difference velocity',
                                overshoot='excursion beyond target along command direction; null for unchanged target',
                                tracking_gate='hold <5 deg; dynamics mean final-1s error <.04 rad, final error <.05 rad, final-1s range <.04 rad'),
    )
