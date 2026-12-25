"""C3 的固定场景取证；只观察与检查几何，不执行抓取或求解策略。"""
from datetime import datetime
from dataclasses import asdict
from pathlib import Path
import json
import time

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from mobile_manipulator.config.arm_control_cfg import ARM_CONTROL_CFG
from mobile_manipulator.config.gripper_control_cfg import GRIPPER_CONTROL_CFG
from mobile_manipulator.config.camera_demo_cfg import resolve_camera_observation_pose
from mobile_manipulator.control.arm_target import validate_arm_target
from mobile_manipulator.tasks.legacy.ground_truth_grasp import PREGRASP_CLEARANCE_M
from mobile_manipulator.project_paths import GRASP_CORRIDOR_REFERENCE_PATH


def box_entry(origin, rays, position, quaternion_wxyz, size):
    """按真实 box pose 求每条 optical-Z 参数射线的入射距离。"""
    rotation = Rotation.from_quat(np.asarray(quaternion_wxyz)[[1, 2, 3, 0]]).as_matrix()
    local_origin = (origin - np.asarray(position)) @ rotation
    local_rays = rays @ rotation
    half = np.asarray(size) / 2
    parallel = np.abs(local_rays) < 1e-12
    safe_rays = np.where(parallel, 1., local_rays)
    a = (-half - local_origin) / safe_rays
    b = (half - local_origin) / safe_rays
    near_axis = np.where(parallel, -np.inf, np.minimum(a, b))
    far_axis = np.where(parallel, np.inf, np.maximum(a, b))
    outside = np.any(parallel & (np.abs(local_origin) > half), axis=-1)
    near, far = near_axis.max(axis=-1), far_axis.min(axis=-1)
    return np.where(~outside & (far >= near) & (far > 0.), np.maximum(near, 0.), np.inf)


def _pose(position, quat):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(np.asarray(quat)[[1, 2, 3, 0]]).as_matrix()
    matrix[:3, 3] = position
    return matrix


def _advance(demo, app, n):
    from mobile_manipulator.tasks.safety import task_step
    ticket = demo.safety_ticket()
    for _ in range(n):
        if not app.is_running() or not demo.sim.is_playing():
            raise RuntimeError('C3 simulator stopped during capture')
        task_step(demo, ticket)


def _observe(demo, app):
    _, joint5 = resolve_camera_observation_pose('real_intrinsics')
    q = demo.arm_home[0].cpu().numpy().copy()
    q[4] = np.deg2rad(joint5)
    q = validate_arm_target(q.tolist(), demo.arm_joint_limits)
    demo.arm_command.move(q, demo.sim.cfg.dt, ARM_CONTROL_CFG.development_motion_speed_rad_s, source='mission03_observation')
    deadline = time.monotonic() + 120.
    while demo.arm_command.state != 'HOLD':
        _advance(demo, app, 1)
        if time.monotonic() > deadline:
            raise TimeoutError('C3 observation trajectory timeout')
    _advance(demo, app, 240)
    return q


def _mesh_surface_samples(stage, name):
    """读取真实 finger collision mesh 顶点及三角面内部点，坐标相对 body。"""
    from pxr import Usd, UsdGeom, UsdPhysics
    root = stage.GetPrimAtPath('/World/Robot')
    body = next(p for p in Usd.PrimRange(root) if p.GetName() == name and p.HasAPI(UsdPhysics.RigidBodyAPI))
    cache = UsdGeom.XformCache()
    inv_body = cache.GetLocalToWorldTransform(body).GetInverse()
    samples, paths = [], []
    for p in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh) or '/collisions' not in str(p.GetPath()):
            continue
        mesh = UsdGeom.Mesh(p)
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        counts = list(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        surface = [vertices]
        offset = 0
        triangles = []
        for count in counts:
            face = indices[offset:offset + count]
            for k in range(1, count - 1):
                triangles.append(vertices[[face[0], face[k], face[k + 1]]])
            offset += count
        triangles = np.asarray(triangles)
        # 每个点都在 authored 三角面上；不是填满 bounding box 的假样本。
        for a, b in ((1/3, 1/3), (.2, .2), (.6, .2), (.2, .6)):
            surface.append(a * triangles[:, 0] + b * triangles[:, 1] + (1-a-b) * triangles[:, 2])
        local = np.concatenate(surface)
        relative = np.asarray(cache.GetLocalToWorldTransform(p) * inv_body).T
        samples.append(local @ relative[:3, :3].T + relative[:3, 3])
        paths.append(str(p.GetPath()))
    if not samples:
        raise RuntimeError(f'C3 missing collision mesh for {name}')
    return np.concatenate(samples), paths


def direct_grasp_obstruction(demo, root):
    """离线放置 C2 已验证 finger mesh pose；绝不向 PhysX 写入这些 pose。"""
    if demo.gripper.cfg.driver_joint_name != GRIPPER_CONTROL_CFG.driver_joint_name:
        raise RuntimeError('C3 corridor reference contains legacy_g1 finger geometry/poses; '
                           "set selection.type: legacy_g1 in config/values/gripper.yaml for this diagnostic. "
                           'Parallel gripper corridor reference is not validated.')
    reference_path = GRASP_CORRIDOR_REFERENCE_PATH
    reference = json.loads(reference_path.read_text())
    if not reference['pass_test']:
        raise RuntimeError('C3 requires a passed C2 geometry reference')
    obstacle = demo.scene.cfg.occluder
    lo = np.asarray(obstacle.position) - np.asarray(obstacle.size) / 2
    hi = np.asarray(obstacle.position) + np.asarray(obstacle.size) / 2
    target = demo.scene.target.data.root_pos_w[0].cpu().numpy()
    shift = target - np.asarray(reference['target_pose_world']['position'])
    down = np.asarray(reference['gripper_axes']['tool_approach_plus_z'])
    raise_m = reference['fingertip_placement']['world_raise_m']
    rows = []
    for name in ('xarm_left_finger', 'xarm_right_finger'):
        local, paths = _mesh_surface_samples(demo.sim.stage, name)
        pre = reference['fingertip_placement']['pregrasp_mesh_bounds'][name]
        close = reference['post_close_diagnostic']['finger_mesh_world_bounds'][name]
        pre_matrix = _pose(pre['body_position'], pre['body_quaternion_wxyz'])
        open_points = local @ pre_matrix[:3, :3].T + pre_matrix[:3, 3] + shift + [0., 0., raise_m]
        witness = None
        for fraction in np.linspace(0., 1., 81):
            points = open_points + down * PREGRASP_CLEARANCE_M * fraction
            inside = np.all((points > lo + 1e-6) & (points < hi - 1e-6), axis=1)
            if inside.any():
                witness = dict(stage='open_finger_approach', approach_fraction=float(fraction),
                               mesh_surface_point_world=points[np.flatnonzero(inside)[0]].tolist())
                break
        close_matrix = _pose(close['body_position'], close['body_quaternion_wxyz'])
        closed_points = local @ close_matrix[:3, :3].T + close_matrix[:3, 3] + shift
        if witness is None:
            inside = np.all((closed_points > lo + 1e-6) & (closed_points < hi - 1e-6), axis=1)
            if inside.any():
                witness = dict(stage='C2_closed_finger_manipulation',
                               mesh_surface_point_world=closed_points[np.flatnonzero(inside)[0]].tolist())
        all_points = np.concatenate([open_points, open_points + down * PREGRASP_CLEARANCE_M, closed_points])
        rows.append(dict(finger=name, collision_mesh_paths=paths,
                         corridor_aabb_min=all_points.min(axis=0).tolist(),
                         corridor_aabb_max=all_points.max(axis=0).tolist(), witness=witness))
    return dict(result='BLOCKED' if any(r['witness'] is not None for r in rows) else 'NOT_BLOCKED',
                reference=str(reference_path.relative_to(root)), reference_base_staging=reference.get('base_staging'),
                current_base_position=demo.robot.data.root_pos_w[0].cpu().numpy().tolist(),
                target_translation_from_reference_m=shift.tolist(), fingers=rows,
                obstacle_aabb_min=lo.tolist(), obstacle_aabb_max=hi.tolist(),
                method='C2 recorded finger poses + actual collision mesh surface points + 8 cm approach sweep; no robot motion',
                limitation='Target-space corridor obstruction only; C2 reference used base staging. No current-base IK or grasp execution.')


def _capture(demo, app, out, label):
    # RGB、Depth、pose 同一 acquisition step。
    previous = demo.wrist_camera.last_frame
    while demo.wrist_camera.last_frame == previous:
        _advance(demo, app, 1)
    data = demo.wrist_camera.sensor.data
    rgb = data.output['rgb'][0].cpu().numpy().copy()
    depth = data.output['distance_to_image_plane'][0, :, :, 0].cpu().numpy().copy()
    K = data.intrinsic_matrices[0].cpu().numpy().copy()
    T = _pose(data.pos_w[0].cpu().numpy(), data.quat_w_ros[0].cpu().numpy())
    target_state = demo.scene.target.data.root_state_w[0].cpu().numpy().copy()
    obstacle = demo.scene.cfg.occluder
    obstacle_state = demo.scene.occluder.data.root_state_w[0].cpu().numpy().copy()
    obstacle_T = _pose(obstacle_state[:3], obstacle_state[3:7])
    obstacle_quat = obstacle_state[3:7]
    yy, xx = np.mgrid[:depth.shape[0], :depth.shape[1]]
    rays = np.stack([(xx + .5 - K[0, 2]) / K[0, 0],
                     (yy + .5 - K[1, 2]) / K[1, 1], np.ones_like(xx)], axis=-1) @ T[:3, :3].T
    target_z = box_entry(T[:3, 3], rays, target_state[:3], target_state[3:7], demo.scene.cfg.target_size)
    occluder_z = box_entry(T[:3, 3], rays, obstacle_T[:3, 3], obstacle_quat, obstacle.size)
    footprint = np.isfinite(target_z)
    blocked = footprint & (occluder_z < target_z)
    visible = footprint & ~blocked
    # 去掉 silhouette 一像素以减少 raster sample / edge convention 的影响。
    from scipy.ndimage import binary_erosion
    visible_inner = binary_erosion(visible, iterations=1)
    blocked_inner = binary_erosion(blocked, iterations=1)
    red = (rgb[:, :, 0].astype(float) > 1.5 * rgb[:, :, 1]) & (rgb[:, :, 0].astype(float) > 1.5 * rgb[:, :, 2])
    blue = (rgb[:, :, 2].astype(float) > 1.3 * rgb[:, :, 0]) & (rgb[:, :, 2].astype(float) > 1.1 * rgb[:, :, 1])
    red_visible = int((visible_inner & red).sum())
    blue_blocked = int((blocked_inner & blue).sum())
    visible_match = visible_inner & np.isfinite(depth) & (np.abs(depth - target_z) < .008)
    blocked_match = blocked_inner & np.isfinite(depth) & (np.abs(depth - occluder_z) < .008)
    count = int(footprint.sum()); hidden = int(blocked.sum()); shown = int(visible.sum())
    partial = (count > 500 and .2 <= hidden / max(count, 1) <= .8 and shown >= 200
               and red_visible >= 100 and blue_blocked >= 100
               and visible_match.sum() >= .8 * visible_inner.sum()
               and blocked_match.sum() >= .8 * blocked_inner.sum())
    Image.fromarray(rgb).save(out / f'rgb_{label}.png')
    np.save(out / f'depth_{label}.npy', depth)
    valid = np.isfinite(depth) & (depth > 0) & (depth <= demo.wrist_camera.cfg.clipping_range[1])
    view = np.zeros(depth.shape, dtype=np.uint8)
    view[valid] = np.clip(255 * (1 - np.log1p(depth[valid]) / np.log1p(10)), 1, 255).astype(np.uint8)
    Image.fromarray(view).save(out / f'depth_{label}.png')
    np.savez_compressed(out / f'truth_masks_{label}.npz', target_footprint=footprint,
                        occluded=blocked, visible=visible)
    return dict(target_pose=dict(position=target_state[:3].tolist(), quaternion_wxyz=target_state[3:7].tolist()),
                target_size=list(demo.scene.cfg.target_size),
                occluder_pose=dict(position=obstacle_T[:3, 3].tolist(), quaternion_wxyz=obstacle_quat.tolist()),
                occluder_size=list(obstacle.size), camera_T_world_optical=T.tolist(), K=K.tolist(),
                base_position=demo.robot.data.root_pos_w[0].cpu().numpy().tolist(),
                arm_q=demo.robot.data.joint_pos[0, demo.ids].cpu().numpy().tolist(),
                frame=demo.wrist_camera.last_frame, depth_type='distance_to_image_plane',
                depth_valid_range_m=[float(depth[valid].min()), float(depth[valid].max())],
                partial_occlusion=dict(pass_test=bool(partial), target_footprint_pixels=count,
                    occluded_pixels=hidden, visible_pixels=shown, occluded_fraction=hidden/max(count, 1),
                    red_visible_inner_pixels=red_visible, blue_occluded_inner_pixels=blue_blocked,
                    visible_depth_match_pixels=int(visible_match.sum()), visible_inner_pixels=int(visible_inner.sum()),
                    occluded_depth_match_pixels=int(blocked_match.sum()), occluded_inner_pixels=int(blocked_inner.sum()),
                    definition='C3-only sanity: 20–80% target-ray obstruction + remaining RGB-red target and RGB-blue obstacle + depth agreement; not an RL metric'))


def run(demo, app, root: Path, *, check=False):
    from mobile_manipulator.control.contact_safety import SafetyStopError
    from pxr import Usd, UsdGeom, UsdPhysics, UsdLux
    import carb.settings
    cfg = demo.scene.cfg
    out = root / 'generated/evidence/occlusion_scene' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    report = dict(pass_test=False, scene='occlusion40_wide' if cfg.table_width == 1.60 else 'occlusion40',
                  configuration=asdict(cfg), captures={}, resets=[],
                  base_commands_sent=False, grasp_executed=False)
    try:
        obstacle = cfg.occluder
        prim = demo.sim.stage.GetPrimAtPath(obstacle.path)
        children = list(Usd.PrimRange(prim))
        assert demo.scene.occluder is not None
        assert prim.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
        colliders = [p for p in children if p.HasAPI(UsdPhysics.CollisionAPI)]
        assert colliders and all(UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() for p in colliders)
        lo = np.asarray(obstacle.position) - np.asarray(obstacle.size)/2
        hi = np.asarray(obstacle.position) + np.asarray(obstacle.size)/2
        initial = np.asarray(cfg.target_position)
        separation = np.maximum(lo - (initial + np.asarray(cfg.target_size)/2),
                                initial - np.asarray(cfg.target_size)/2 - hi)
        assert np.any(separation > 0), 'Initial cube/occluder penetration'
        assert abs(lo[2] - cfg.table_height) < 1e-8, 'Occluder base must rest on table top'
        assert lo[0] >= cfg.table_front_edge_x and hi[0] <= cfg.table_front_edge_x+cfg.table_depth
        assert lo[1] >= cfg.table_center_y-cfg.table_width/2 and hi[1] <= cfg.table_center_y+cfg.table_width/2
        # 初始 robot runtime body bounds 与障碍物分离；不进行碰撞运动实验。
        robot_front, _ = demo._robot_planar_envelope()
        assert robot_front < lo[0], 'Initial robot/occluder bounds overlap'
        report['geometry'] = dict(static=False, mass_kg=obstacle.mass,
                                  collision_paths=[str(p.GetPath()) for p in colliders],
                                  target_axis_separation_m=separation.tolist(), table_penetration=False,
                                  initial_robot_front_x=robot_front, initial_robot_gap_x_m=float(lo[0]-robot_front))
        _advance(demo, app, 360)
        report['observation_target_q'] = _observe(demo, app)
        report['captures']['initial'] = _capture(demo, app, out, 'initial')
        report['direct_grasp'] = direct_grasp_obstruction(demo, root)
        assert report['direct_grasp']['result'] == 'BLOCKED', 'C2 corridor NOT_BLOCKED'
        assert report['captures']['initial']['partial_occlusion']['pass_test'], 'Partial occlusion gate failed'
        settings = carb.settings.get_settings()
        keys = ['/rtx/rendermode', '/rtx/post/aa/op', '/rtx/post/dlss/execMode',
                '/rtx/sceneDb/ambientLightIntensity', '/rtx/useViewLightingMode', '/rtx/shadows/enabled']
        report['renderer_settings'] = {k: settings.get(k) for k in keys}
        report['lights'] = [str(p.GetPath()) for p in demo.sim.stage.Traverse() if p.HasAPI(UsdLux.LightAPI)]
        assert report['lights'] == ['/World/Light']
        if check:
            sensor = demo.wrist_camera.sensor
            for i in range(2):
                epoch = demo.wrist_camera.epoch
                demo.reset()
                reset_target = demo.scene.target.data.root_pos_w[0].cpu().numpy().copy()
                assert np.allclose(reset_target, cfg.target_position, atol=1e-6), 'Target reset pose mismatch'
                assert np.max(np.abs(demo.scene.target.data.root_state_w[0, 7:].cpu().numpy())) < 1e-6
                reset_occluder = demo.scene.occluder.data.root_state_w[0].cpu().numpy().copy()
                assert np.allclose(reset_occluder[:3], obstacle.spawn_position, atol=1e-6)
                assert np.allclose(reset_occluder[3:7], [1., 0., 0., 0.], atol=1e-6)
                assert np.max(np.abs(reset_occluder[7:])) < 1e-6
                _advance(demo, app, 360)
                _observe(demo, app)
                label = f'reset_{i+1}'
                row = _capture(demo, app, out, label)
                report['captures'][label] = row
                assert row['partial_occlusion']['pass_test']
                assert np.allclose(row['occluder_pose']['position'], obstacle.position, atol=.002)
                assert demo.wrist_camera.sensor is sensor and demo.wrist_camera.epoch > epoch
                assert abs(row['target_pose']['position'][2] - (cfg.table_height + cfg.target_size[2]/2)) < .002
                report['resets'].append(dict(pass_test=True, restored_target_initial_position=reset_target.tolist(),
                                             restored_occluder_initial_position=reset_occluder[:3].tolist(),
                                             dynamic_occluder_settled=True, same_camera_sensor=True))
        report['pass_test'] = True
    except SafetyStopError as exc:
        report.update(pass_test=False, failure_reason=exc.failure_reason, error=str(exc))
    finally:
        (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(f'C3_OCCLUSION_RESULT {report["pass_test"]} {out}', flush=True)
    return report
