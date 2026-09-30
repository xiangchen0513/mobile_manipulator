"""One deterministic, simulator-ground-truth top-down physical grasp example.

IK uses the Isaac Lab DifferentialIKController (DLS) with FK/Jacobian evaluated
from the generated robot URDF. Solved joint targets are executed only through
the project's normal absolute-position trajectory and gripper action paths.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json
import math
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.control.arm_target import (
    DEFAULT_ARM_TARGET_SPEED_RAD_S, validate_arm_target,
)
from mobile_manipulator.config.arm_control_cfg import ARM_CONTROL_CFG
from mobile_manipulator.config.gripper_control_cfg import GRIPPER_CONTROL_CFG


DT = 1 / 120
APPROACH_SPEED_RAD_S = math.radians(25.)  # C2 provisional final-approach speed
# Tool-base-to-target-center offset. Derived from the URDF pivots and 6.7 cm
# G1 finger collision mesh: put the fingertip about 2 cm above table height,
# leaving approximately 3 cm of the finger side alongside the 5 cm cube.
FINGER_TARGET_CENTER_OFFSET_M = .1385
PREGRASP_CLEARANCE_M = .08
FINGER_ENGAGEMENT_M = .03
FINGERTIP_TABLE_CLEARANCE_M = .02
LIFT_DISTANCE_M = .12
SETTLE_TIMEOUT_STEPS = 1200
HOLD_STEPS = 60  # 0.5 simulation seconds at 120 Hz
POSITION_TOL_M = .008
ORIENTATION_TOL_RAD = math.radians(2.)


def _rpy(values):
    return Rotation.from_euler('xyz', values)


class UrdfArmChain:
    """Small fixed-chain FK and geometric Jacobian for this one URDF arm path."""
    def __init__(self, urdf_path, root_link='xarm_link_base', end_link='xarm_xarm_gripper_base_link'):
        xml = ET.parse(urdf_path).getroot()
        joints = {}
        for joint in xml.findall('joint'):
            parent, child = joint.find('parent').get('link'), joint.find('child').get('link')
            origin = joint.find('origin')
            xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
            axis = joint.find('axis')
            joints[child] = (parent, joint.get('name'), joint.get('type'), xyz, rpy,
                             np.fromstring(axis.get('xyz', '1 0 0'), sep=' ') if axis is not None else np.array([1.,0.,0.]))
        self.joints_by_child = joints
        self.root_link = root_link
        path, cursor = [], end_link
        while cursor != root_link:
            if cursor not in joints:
                raise ValueError(f'URDF has no chain {root_link} -> {end_link}; missing {cursor}')
            entry = joints[cursor]
            path.append((cursor, *entry))
            cursor = entry[0]
        self.path = list(reversed(path))
        self.arm_joint_names = tuple(name for _, _, name, kind, *_ in self.path if kind != 'fixed')
        if self.arm_joint_names != ARM_CONTROL_CFG.joint_names:
            raise ValueError(f'Unexpected arm chain order: {self.arm_joint_names}')

    def fixed_transform(self, root_link, end_link):
        path, cursor = [], end_link
        while cursor != root_link:
            if cursor not in self.joints_by_child:
                raise ValueError(f'URDF has no fixed chain {root_link} -> {end_link}')
            entry = self.joints_by_child[cursor]
            if entry[2] != 'fixed': raise ValueError(f'{cursor} is not a fixed-link chain')
            path.append(entry); cursor = entry[0]
        p, r = np.zeros(3), Rotation.identity()
        for parent, name, kind, xyz, rpy, axis in reversed(path):
            p += r.apply(xyz); r = r * _rpy(rpy)
        return p, r

    def fk_jacobian(self, q):
        p, rot = np.zeros(3), Rotation.identity()
        axes, origins = [], []
        for _, _, name, kind, xyz, rpy, axis in self.path:
            p = p + rot.apply(xyz)
            rot = rot * _rpy(rpy)
            if kind != 'fixed':
                origins.append(p.copy())
                axes.append(rot.apply(axis / np.linalg.norm(axis)))
                index = len(axes) - 1
                rot = rot * Rotation.from_rotvec(axis / np.linalg.norm(axis) * float(q[index]))
        jac = np.zeros((6, 6))
        for i, (origin, axis) in enumerate(zip(origins, axes)):
            jac[:3, i] = np.cross(axis, p - origin)
            jac[3:, i] = axis
        return p, rot, jac


def _pose_error(position, rotation, goal_p, goal_r):
    dp = goal_p - position
    dr = (goal_r * rotation.inv()).as_rotvec()
    return float(np.linalg.norm(dp)), float(np.linalg.norm(dr))


def _solve_ik(chain, goal_p, goal_r, seed, limits, torch, DifferentialIKController,
              DifferentialIKControllerCfg, *, max_iterations=500):
    controller = DifferentialIKController(
        DifferentialIKControllerCfg(command_type='pose', use_relative_mode=False, ik_method='dls'),
        num_envs=1, device='cpu')
    quat_xyzw = goal_r.as_quat()
    command = torch.tensor([[*goal_p.tolist(), quat_xyzw[3], *quat_xyzw[:3]],], dtype=torch.float32)
    controller.set_command(command)
    q = np.asarray(seed, dtype=np.float64).copy()
    for iteration in range(max_iterations):
        p, rot, jac = chain.fk_jacobian(q)
        p_err, r_err = _pose_error(p, rot, goal_p, goal_r)
        if p_err <= POSITION_TOL_M and r_err <= ORIENTATION_TOL_RAD:
            return q, dict(position_error_m=p_err, orientation_error_rad=r_err,
                            iterations=iteration, converged=True)
        current_quat = rot.as_quat()
        out = controller.compute(
            torch.tensor(p[None, :], dtype=torch.float32),
            torch.tensor([[current_quat[3], *current_quat[:3]]], dtype=torch.float32),
            torch.tensor(jac[None, :, :], dtype=torch.float32),
            torch.tensor(q[None, :], dtype=torch.float32),
        )[0].numpy()
        delta = out - q
        # Bounded DLS updates keep the deterministic branch search near its seed.
        step_scale = min(1., .20 / max(float(np.max(np.abs(delta))), 1e-12))
        q = q + .7 * step_scale * delta
        q = np.minimum(np.maximum(q, limits[:, 0] + 1e-5), limits[:, 1] - 1e-5)
    p, rot, _ = chain.fk_jacobian(q)
    p_err, r_err = _pose_error(p, rot, goal_p, goal_r)
    return q, dict(position_error_m=p_err, orientation_error_rad=r_err,
                   iterations=max_iterations, converged=False)


def _body_state(demo, name):
    aliases = {'xarm_link_base': 'base_footprint',
               'xarm_xarm_gripper_base_link': 'xarm_link6'}
    name = aliases.get(name, name)
    try:
        index = demo.robot.body_names.index(name)
    except ValueError as exc:
        raise RuntimeError(f'Expected articulation body {name!r}; got {demo.robot.body_names}') from exc
    return demo.robot.data.body_state_w[0, index].detach().cpu().numpy().copy()


def _object_state(target):
    return target.data.root_state_w[0].detach().cpu().numpy().copy()


def _jsonable(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, (np.floating, np.integer)): return value.item()
    if isinstance(value, dict): return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_jsonable(v) for v in value]
    return value


def _settle_target(demo, app):
    recent = []
    for step in range(SETTLE_TIMEOUT_STEPS):
        if not app.is_running() or not demo.sim.is_playing():
            raise RuntimeError('PHYSICS_ERROR: simulator stopped while target settled')
        demo.step()
        state = _object_state(demo.scene.target)
        if not np.isfinite(state).all(): raise RuntimeError('PHYSICS_ERROR: non-finite target state')
        recent.append(state[:3])
        if len(recent) > 60: recent.pop(0)
        if len(recent) == 60:
            pos = np.asarray(recent)
            fd = np.diff(pos, axis=0) / DT
            if np.max(np.ptp(pos, axis=0)) < .001 and np.max(np.linalg.norm(fd, axis=1)) < .01:
                return state.copy(), step + 1
    raise RuntimeError('TARGET_NOT_SETTLED: cube did not settle within 10 simulation seconds')


def stage_base_at_table(demo, app, *, cruise_speed_m_s=.08):
    """复用 C2 guard 前移；较快巡航在桌边切回已验证的到位速度。"""
    from mobile_manipulator.config import BASE_COMMAND_LIMITS
    if not np.isfinite(cruise_speed_m_s) or not .08 <= cruise_speed_m_s <= BASE_COMMAND_LIMITS.vx_max:
        raise ValueError('Staging speed must be within [0.08, vx_max]')
    if demo.safety_guard is None:
        raise RuntimeError('BASE_UNREACHABLE: guarded staging requires a scene safety guard')
    initial = demo.snapshot()['position']
    cruise_steps = 0
    approach_steps = 0
    saved_staging = getattr(demo,'legacy_base_staging',False)
    demo.legacy_base_staging = True  # 仅复现 C2 到位停点，不约束正常人工 runtime。
    try:
        for _ in range(1800):
            if not app.is_running(): raise RuntimeError('Simulator closed during guarded base staging')
            speed = cruise_speed_m_s
            if speed > .08:
                front, _ = demo._robot_planar_envelope()
                guard_cfg = demo.safety_guard.cfg
                if guard_cfg.safe_robot_front_x - front <= speed * guard_cfg.prediction_horizon_s + .025:
                    speed = .08
            demo.keyboard.linear_speed = speed
            # 只在开始时设置方向；焦点/stop 清除后不自动重新启动。
            if cruise_steps + approach_steps == 0:
                demo.keyboard.direction = (1, 0, 0)
            demo.step()
            cruise_steps += int(speed > .08)
            approach_steps += int(speed == .08)
            if demo.last_safety.get('triggered'):
                break
        else:
            raise RuntimeError('BASE_UNREACHABLE: staging did not reach the scene safety boundary')
    finally:
        demo.keyboard.clear()
        demo.legacy_base_staging = saved_staging
    return dict(initial=initial, staged=demo.snapshot()['position'], safety_guard=dict(demo.last_safety),
                action_body=[cruise_speed_m_s,0.,0.], approach_speed_m_s=.08,
                cruise_steps=cruise_steps, approach_steps=approach_steps)


def _staging_if_needed(demo, app, solve_poses):
    # Caller first attempts reachability at the initial base pose. If needed,
    # the only allowed staging motion is guarded +X at 0.08 m/s, y/yaw held 0.
    initial = demo.snapshot()['position']
    base_staging = None
    result = solve_poses()
    if result is not None:
        return initial, base_staging, result
    if demo.safety_guard is None:
        raise RuntimeError('BASE_UNREACHABLE: no reachable IK branch at current base pose')
    stage_base_at_table(demo, app)
    base_staging = demo.snapshot()['position']
    result = solve_poses()
    if result is None:
        raise RuntimeError('SAFETY_BOUND_BLOCKED: target IK remained unreachable at guarded +X staging limit')
    return initial, base_staging, result


def _plan(demo, target_position, chain, torch, DifferentialIKController, DifferentialIKControllerCfg,
          *, world_raise_m=0., grasp_orientation_world_wxyz=None):
    base = _body_state(demo, 'xarm_link_base')
    gripper = _body_state(demo, 'xarm_xarm_gripper_base_link')
    root_p = base[:3]
    root_r = Rotation.from_quat([base[4], base[5], base[6], base[3]])
    base_offset_p, base_offset_r = chain.fixed_transform('base_footprint', 'xarm_link_base')
    base_p = root_p + root_r.apply(base_offset_p)
    base_r = root_r * base_offset_r
    orientation = gripper[3:7] if grasp_orientation_world_wxyz is None else grasp_orientation_world_wxyz
    current_tool_r = Rotation.from_quat(np.asarray(orientation)[[1,2,3,0]])
    down_world = current_tool_r.apply([0., 0., 1.])
    jaw_world = current_tool_r.apply([0., 1., 0.])
    if down_world[2] > -.90:
        raise RuntimeError(f'IK_UNSAFE_CONFIGURATION: current tool +Z is not top-down: {down_world.tolist()}')
    if abs(jaw_world[2]) > .15:
        raise RuntimeError(f'IK_UNSAFE_CONFIGURATION: gripper closing axis is not horizontal: {jaw_world.tolist()}')
    target_p = np.asarray(target_position, dtype=float)
    grasp_world_p = target_p - down_world * FINGER_TARGET_CENTER_OFFSET_M + np.array([0., 0., world_raise_m])
    pre_world_p = grasp_world_p - down_world * PREGRASP_CLEARANCE_M
    lift_world_p = grasp_world_p - down_world * LIFT_DISTANCE_M
    targets_world = {'pregrasp': pre_world_p, 'grasp': grasp_world_p, 'lift': lift_world_p}
    q_now = demo.robot.data.joint_pos[0, demo.ids].detach().cpu().numpy().copy()
    limits = np.asarray(demo.runtime_server.limits, dtype=float)
    solved = {}
    seeds = [q_now]
    # Two deterministic, nearby branch seeds only; no pose candidate sampling.
    for sign in (-1., 1.):
        seed = q_now.copy(); seed[0] = np.clip(seed[0] + sign * .35, limits[0,0]+.02, limits[0,1]-.02)
        seeds.append(seed)
    for name, p_world in targets_world.items():
        p_goal = base_r.inv().apply(p_world - base_p)
        r_goal = base_r.inv() * current_tool_r
        candidates = []
        for seed in seeds:
            q, metrics = _solve_ik(chain, p_goal, r_goal, seed, limits, torch,
                                   DifferentialIKController, DifferentialIKControllerCfg)
            try:
                q = np.asarray(validate_arm_target(q.tolist(), limits.tolist()))
            except ValueError:
                continue
            if metrics['converged']:
                # Prefer the solution nearest the live arm state; keep all chosen
                # targets within the validated limited workspace of this pose.
                candidates.append((float(np.linalg.norm(q-q_now)), q, metrics))
        if not candidates:
            return None
        _, q, metrics = min(candidates, key=lambda item: item[0])
        # FK is repeated independently for evidence and bounds checks.
        fk_p, fk_r, _ = chain.fk_jacobian(q)
        metrics['position_error_m'], metrics['orientation_error_rad'] = _pose_error(fk_p, fk_r, p_goal, r_goal)
        metrics['joint_limit_valid'] = True
        solved[name] = dict(q=q.tolist(), **metrics, goal_world_position=p_world.tolist(),
                            goal_world_quaternion_wxyz=[current_tool_r.as_quat()[3], *current_tool_r.as_quat()[:3]])
    return dict(solved=solved, world_axes=dict(tool_approach_plus_z=down_world.tolist(), jaw_opening_plus_y=jaw_world.tolist()),
                grasp_world_position=grasp_world_p.tolist(), world_raise_m=float(world_raise_m))


def _finger_mesh_world_bounds(demo, name):
    """World AABB of the authored collision/visual mesh on a live finger body."""
    from itertools import product
    from pxr import Usd, UsdGeom, UsdPhysics
    root = demo.sim.stage.GetPrimAtPath('/World/Robot')
    prim = next((p for p in Usd.PrimRange(root) if p.GetName() == name and p.HasAPI(UsdPhysics.RigidBodyAPI)), None)
    if prim is None: raise RuntimeError(f'GRASP_GEOMETRY_ERROR: missing finger rigid-body prim {name}')
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
    local = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
    lo, hi = np.asarray(local.GetMin()), np.asarray(local.GetMax())
    corners = np.asarray(list(product(*zip(lo, hi))))
    state = _body_state(demo, name)
    rotation = Rotation.from_quat([state[4],state[5],state[6],state[3]])
    world = rotation.apply(corners) + state[:3]
    return dict(min=world.min(axis=0), max=world.max(axis=0), local_min=lo, local_max=hi,
                body_position=state[:3], body_quaternion_wxyz=state[[3,4,5,6]])


def _execute_arm_target(demo, app, q, speed, on_step=None):
    q = validate_arm_target(list(q), demo.runtime_server.limits)
    demo.arm_command.move(q, DT, speed=speed, mode='linear')
    ticks = 0
    while demo.arm_command.state != 'HOLD':
        if not app.is_running() or not demo.sim.is_playing(): raise RuntimeError('ARM_TIMEOUT: simulator stopped during arm trajectory')
        demo.step(); ticks += 1
        if on_step is not None: on_step()
        if ticks > 2400: raise RuntimeError('ARM_TIMEOUT: trajectory exceeded 20 simulation seconds')
    for _ in range(60):
        demo.step()
        if on_step is not None: on_step()
    actual = demo.robot.data.joint_pos[0, demo.ids].detach().cpu().numpy()
    error = float(np.max(np.abs(actual - np.asarray(q))))
    if not np.isfinite(actual).all(): raise RuntimeError('PHYSICS_ERROR: non-finite arm state')
    if error > .08: raise RuntimeError(f'ARM_TIMEOUT: arm tracking error {error:.4f} rad')
    return dict(steps=ticks, max_joint_error_rad=error, target_q=list(q), speed_rad_s=speed)


def execute_trial(demo, app, root, trial_index, chain, ik_types, *, out_dir, grasp_orientation_world_wxyz=None,
                  stable_contact_close=False, lift_speed_rad_s=APPROACH_SPEED_RAD_S):
    torch, DifferentialIKController, DifferentialIKControllerCfg = ik_types
    row = dict(trial=trial_index, pass_test=False, stages=[])
    try:
        if trial_index > 1:
            before = demo.reset_count; demo.reset()
            for _ in range(300): demo.step()
            if demo.reset_count != before + 1: raise RuntimeError('PHYSICS_ERROR: reset count did not advance')
        # Let the GUI's standard support audit finish, then settle the dynamic target.
        while demo.settle_steps:
            if not app.is_running(): raise RuntimeError('PHYSICS_ERROR: simulator stopped during startup')
            demo.step()
        initial_object, settle_steps = _settle_target(demo, app)
        cube_initial_position = initial_object[:3].copy()
        cube_z_history = [float(cube_initial_position[2])]
        record_cube_z = lambda: cube_z_history.append(float(_object_state(demo.scene.target)[2]))
        row.update(target_pose_world=dict(position=cube_initial_position.tolist(),
                    quaternion_wxyz=initial_object[3:7].tolist()), target_settle_steps=settle_steps,
                    target_initial_z=float(cube_initial_position[2]), cube_initial_z=float(cube_initial_position[2]),
                    target_size_m=list(demo.scene.cfg.target_size),
                    base_initial=demo.snapshot()['position'])

        import torch as torch_module
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
        # Keep imports explicit after AppLauncher has constructed Kit.
        if not ik_types:
            ik_types = (torch_module, DifferentialIKController, DifferentialIKControllerCfg)
        raise_m = 0.
        def solve():
            return _plan(demo, cube_initial_position, chain, *ik_types, world_raise_m=raise_m,
                         grasp_orientation_world_wxyz=grasp_orientation_world_wxyz)
        base_initial, base_staging, plan = _staging_if_needed(demo, app, solve)
        if base_staging is not None:
            row['base_staging'] = dict(initial=base_initial, staged=base_staging,
                safety_guard=dict(demo.last_safety), action_body=[.08,0.,0.])
        row['poses'] = plan['solved']; row['gripper_axes'] = plan['world_axes']
        row['grasp_world_position'] = plan['grasp_world_position']

        # Ground-truth cube pose is read only after dynamic settling above.
        demo.gripper.set_target(1.)
        open_steps = 0
        while open_steps < 360 and abs(float(demo.robot.data.joint_pos[0, demo.gripper.joint_ids[0]]) - demo.gripper.joint_target) > .015:
            demo.step(); record_cube_z(); open_steps += 1
        row['stages'].append(dict(name='open_gripper', target_g=1., steps=open_steps))
        move = _execute_arm_target(demo, app, plan['solved']['pregrasp']['q'], DEFAULT_ARM_TARGET_SPEED_RAD_S, record_cube_z)
        row['stages'].append(dict(name='move_pregrasp', **move))
        # Measure the current mesh bounds in world coordinates, then set exactly
        # 3 cm of finger height alongside the 5 cm cube while retaining 2 cm
        # clearance above the tabletop. This is geometry placement, not a
        # collision solver and does not alter any source/USD collision shape.
        desired_tip_z = demo.scene.cfg.table_height + demo.scene.cfg.target_size[2] - FINGER_ENGAGEMENT_M
        pre_bounds = {name: _finger_mesh_world_bounds(demo, name)
                      for name in ('xarm_left_finger','xarm_right_finger')}
        predicted_tip_z = min(bounds['min'][2] - PREGRASP_CLEARANCE_M for bounds in pre_bounds.values())
        raise_m = desired_tip_z - predicted_tip_z
        if not math.isfinite(raise_m) or abs(raise_m) > .12:
            raise RuntimeError(f'GRASP_GEOMETRY_ERROR: computed fingertip adjustment is unsafe: {raise_m}')
        if abs(raise_m) > .003:
            adjusted = solve()
            if adjusted is None:
                raise RuntimeError('IK_GRASP_FAIL: adjusted 3 cm finger engagement pose is unreachable')
            plan = adjusted
            row['fingertip_placement'] = dict(pregrasp_mesh_bounds={n:_jsonable(v) for n,v in pre_bounds.items()},
                predicted_tip_z_m=float(predicted_tip_z), desired_tip_z_m=float(desired_tip_z),
                world_raise_m=float(raise_m), engagement_m=FINGER_ENGAGEMENT_M,
                table_clearance_m=FINGERTIP_TABLE_CLEARANCE_M)
            move = _execute_arm_target(demo, app, plan['solved']['pregrasp']['q'], DEFAULT_ARM_TARGET_SPEED_RAD_S, record_cube_z)
            row['stages'].append(dict(name='adjusted_pregrasp', **move))
        else:
            row['fingertip_placement'] = dict(pregrasp_mesh_bounds={n:_jsonable(v) for n,v in pre_bounds.items()},
                predicted_tip_z_m=float(predicted_tip_z), desired_tip_z_m=float(desired_tip_z),
                world_raise_m=0., engagement_m=FINGER_ENGAGEMENT_M,
                table_clearance_m=FINGERTIP_TABLE_CLEARANCE_M)
        row['poses'] = plan['solved']; row['grasp_world_position'] = plan['grasp_world_position']
        move = _execute_arm_target(demo, app, plan['solved']['grasp']['q'], APPROACH_SPEED_RAD_S, record_cube_z)
        row['stages'].append(dict(name='approach', **move))

        # Collect real PhysX contacts. No object transform/joint/kinematic edits.
        from pxr import PhysxSchema, PhysicsSchemaTools
        import omni.physx
        target_prim = demo.sim.stage.GetPrimAtPath(demo.scene.cfg.target_path)
        if not target_prim.HasAPI(PhysxSchema.PhysxContactReportAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(target_prim).CreateThresholdAttr(0.)
        contacts_active, contact_events = set(), []
        target_path = demo.scene.cfg.target_path
        finger_tokens = ('xarm_left_finger', 'xarm_right_finger')
        def contact_callback(headers, data):
            for header in headers:
                paths = [str(PhysicsSchemaTools.intToSdfPath(v)) for v in (header.collider0, header.collider1)]
                if target_path not in ' '.join(paths): continue
                fingers = [p for p in paths if any(token in p for token in finger_tokens)]
                if not fingers: continue
                pair = tuple(sorted((target_path, fingers[0])))
                event_type = str(header.type).upper()
                if 'LOST' in event_type: contacts_active.discard(pair)
                elif header.num_contact_data: contacts_active.add(pair)
                contact_events.append(dict(type=event_type, paths=paths, count=int(header.num_contact_data)))
        subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contact_callback)
        print('[GRASP] close: ' + ('waiting for 0.5 s continuous bilateral contact' if stable_contact_close
                                  else 'waiting for closed joint target or timeout'), flush=True)
        demo.gripper.set_target(0.)
        close_steps = 0
        stable_contact_steps = 0
        while close_steps < 480:
            demo.step(); record_cube_z(); close_steps += 1
            driver = float(demo.robot.data.joint_pos[0, demo.gripper.joint_ids[0]])
            bilateral = all(any(token in path for pair in contacts_active for path in pair)
                            for token in finger_tokens)
            stable_contact_steps = stable_contact_steps + 1 if bilateral else 0
            if stable_contact_close:
                if stable_contact_steps >= HOLD_STEPS and close_steps >= 60: break
            elif abs(driver - demo.gripper.joint_target) < .01 and close_steps >= 60:
                break
        extra_hold_steps = 0 if stable_contact_close else HOLD_STEPS
        for _ in range(extra_hold_steps): demo.step(); record_cube_z()
        close_stage = dict(name='close_and_hold', target_g=0., steps=close_steps+extra_hold_steps)
        if stable_contact_close:
            close_stage.update(completion='continuous_bilateral_contact',
                               stable_contact_steps=stable_contact_steps,
                               stable_contact_duration_s=stable_contact_steps*DT)
        row['stages'].append(close_stage)
        finger_contacts = sorted({path for pair in contacts_active for path in pair
                                  if any(token in path for token in finger_tokens)})
        row['contacts_before_lift'] = finger_contacts
        row['post_close_diagnostic'] = dict(
            target_root_state=_object_state(demo.scene.target).tolist(),
            gripper_q={name: float(demo.robot.data.joint_pos[0, demo.robot.joint_names.index(name)])
                       for name in (GRIPPER_CONTROL_CFG.driver_joint_name, *GRIPPER_CONTROL_CFG.follower_joint_names)},
            gripper_target_q=float(demo.gripper.joint_target),
            authored_position_targets=demo.robot.root_physx_view.get_dof_position_targets()[0,
                [demo.robot.joint_names.index(name) for name in (GRIPPER_CONTROL_CFG.driver_joint_name,*GRIPPER_CONTROL_CFG.follower_joint_names)]].detach().cpu().tolist(),
            finger_body_states={name: _body_state(demo, name).tolist()
                                for name in ('xarm_left_finger','xarm_right_finger')},
            finger_mesh_world_bounds={name:_jsonable(_finger_mesh_world_bounds(demo,name))
                                      for name in ('xarm_left_finger','xarm_right_finger')},
            active_finger_contacts=finger_contacts, contact_event_count=len(contact_events),
            contact_events=contact_events[-30:])
        if not all(any(token in path for path in finger_contacts) for token in finger_tokens):
            raise RuntimeError('OBJECT_NOT_PINCHED: no simultaneous left/right finger contact before lift')
        if stable_contact_close and stable_contact_steps < HOLD_STEPS:
            raise RuntimeError('OBJECT_NOT_PINCHED: bilateral contact did not remain stable for 0.5 s')
        before_lift = _object_state(demo.scene.target)
        print(f'[GRASP] close complete: {(close_steps+extra_hold_steps)*DT:.3f} simulation s; '
              f'lift at {math.degrees(lift_speed_rad_s):.1f} deg/s', flush=True)
        grasp_body = _body_state(demo, 'xarm_xarm_gripper_base_link')
        Rg = Rotation.from_quat([grasp_body[4],grasp_body[5],grasp_body[6],grasp_body[3]])
        rel_before = Rg.inv().apply(before_lift[:3]-grasp_body[:3])
        move = _execute_arm_target(demo, app, plan['solved']['lift']['q'], lift_speed_rad_s, record_cube_z)
        row['stages'].append(dict(name='lift', **move))
        print('[GRASP] lift complete; hold/verify 0.5 simulation s', flush=True)
        z_samples, rel_samples = [], []
        for _ in range(HOLD_STEPS):
            demo.step(); record_cube_z()
            state = _object_state(demo.scene.target)
            tool = _body_state(demo, 'xarm_xarm_gripper_base_link')
            Rtool = Rotation.from_quat([tool[4],tool[5],tool[6],tool[3]])
            z_samples.append(float(state[2]))
            rel_samples.append(Rtool.inv().apply(state[:3]-tool[:3]))
        after = _object_state(demo.scene.target)
        size = np.asarray(demo.scene.cfg.target_size)
        cube_bottom = float(after[2] - size[2] / 2)
        rel_after = np.asarray(rel_samples[-1])
        relative_drift = float(np.linalg.norm(rel_after-rel_before))
        finger_contacts_after = sorted({path for pair in contacts_active for path in pair
                                        if any(token in path for token in finger_tokens)})
        row.update(cube_max_z=max(cube_z_history), cube_z_history_m=cube_z_history,
                   cube_stable_z=float(after[2]), cube_stable_bottom_z=cube_bottom,
                   required_bottom_z=demo.scene.cfg.table_height + .05,
                   hold_duration_s=HOLD_STEPS*DT, cube_relative_gripper_before_lift=rel_before.tolist(),
                   cube_relative_gripper_after_hold=rel_after.tolist(), relative_drift_m=relative_drift,
                   finger_contacts_after_lift=finger_contacts_after,
                   contact_events=contact_events[-100:])
        lift_ok = cube_bottom >= demo.scene.cfg.table_height + .05
        stable_ok = relative_drift < .035 and float(np.ptp(z_samples)) < .015
        two_fingers = all(any(token in path for path in finger_contacts_after) for token in finger_tokens)
        if not lift_ok:
            raise RuntimeError('OBJECT_NOT_LIFTED: cube bottom did not reach table top + 0.05 m')
        if not two_fingers or not stable_ok:
            raise RuntimeError('OBJECT_SLIP: lift failed stable two-finger relative hold criterion')
        row['pass_test'] = True
        row['failure_reason'] = None
        row['status'] = 'PASS'
    except Exception as exc:
        message = str(exc)
        categories = ('TARGET_NOT_SETTLED','BASE_UNREACHABLE','SAFETY_BOUND_BLOCKED','IK_PREGRASP_FAIL',
                      'IK_GRASP_FAIL','IK_LIFT_FAIL','IK_UNSAFE_CONFIGURATION','ARM_TIMEOUT',
                      'GRASP_GEOMETRY_ERROR','OBJECT_NOT_PINCHED','OBJECT_SLIP','OBJECT_NOT_LIFTED','PHYSICS_ERROR')
        row['failure_reason'] = next((c for c in categories if message.startswith(c)), 'GRASP_GEOMETRY_ERROR')
        row['error'] = message
        row['status'] = 'FAIL'
        if row['failure_reason'] in ('IK_PREGRASP_FAIL','IK_GRASP_FAIL','IK_LIFT_FAIL'):
            pass
        print(f"[GRASP] trial {trial_index} FAIL {row['failure_reason']}: {message}", flush=True)
    finally:
        if 'subscription' in locals(): subscription = None
        path = Path(out_dir) / f'trial_{trial_index}.json'
        path.write_text(json.dumps(_jsonable(row), indent=2))
    print(f"[GRASP] trial {trial_index} {row['status']}", flush=True)
    return row


def run(demo, app, root, *, trials=1, grasp_orientation_world_wxyz=None,
        stable_contact_close=False, lift_speed_rad_s=APPROACH_SPEED_RAD_S):
    if demo.scene.cfg is None or demo.scene.target is None or demo.scene.cfg.target_path != '/World/Scene/Target':
        raise RuntimeError('Ground-truth grasp requires the tabletop40 dynamic target')
    if trials not in (1, 3): raise ValueError('C2 supports one tutorial trial or three acceptance trials')
    if not math.isfinite(lift_speed_rad_s) or not 0 < lift_speed_rad_s <= DEFAULT_ARM_TARGET_SPEED_RAD_S:
        raise ValueError('Lift speed must be positive and no greater than the validated development speed')
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
    import torch
    from datetime import datetime
    out = root / 'generated/evidence/ground_truth_grasp' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    urdf = root / 'generated/mobile_manipulator_v02_isaac.urdf'
    chain = UrdfArmChain(urdf)
    print(f'[GRASP] IK=IsaacLab DifferentialIKController/DLS; chain={chain.arm_joint_names}; output={out}', flush=True)
    rows = [execute_trial(demo, app, root, i+1, chain,
                          (torch, DifferentialIKController, DifferentialIKControllerCfg), out_dir=out,
                          grasp_orientation_world_wxyz=grasp_orientation_world_wxyz,
                          stable_contact_close=stable_contact_close, lift_speed_rad_s=lift_speed_rad_s)
            for i in range(trials)]
    report = dict(pass_test=all(row['pass_test'] for row in rows) and len(rows) == 3 if trials == 3 else rows[0]['pass_test'],
                   mission_pass=rows[0]['pass_test'], trials=rows,
                   contract=dict(gripper_closed=0., gripper_open=1., action='normalized position g in [0,1]'),
                   motion=dict(development_speed_rad_s=DEFAULT_ARM_TARGET_SPEED_RAD_S,
                               approach_speed_rad_s=APPROACH_SPEED_RAD_S),
                   physical_success=dict(real_finger_cube_contact=True, fake_attachment=False,
                       minimum_cube_bottom_z='table top + 0.05 m', hold_s=HOLD_STEPS*DT))
    (out / 'report.json').write_text(json.dumps(_jsonable(report), indent=2))
    print(f"GROUND_TRUTH_GRASP_RESULT {out} {json.dumps(_jsonable(report))}", flush=True)
    return report
