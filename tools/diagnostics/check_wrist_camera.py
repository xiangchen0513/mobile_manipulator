"""C1 GUI RGB-D/follow/reset validation; no detection, IK, grasp or point cloud."""
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / 'mobile_manipulator/project_paths.py').is_file())


def _observation_joint5_deg(profile, requested=None):
    from mobile_manipulator.config.camera_cfg import REAL_EXTRINSICS_CANDIDATE
    from mobile_manipulator.config.camera_demo_cfg import resolve_camera_observation_pose

    # The candidate extrinsics put the 50 cm surface above the image at 40°.
    if requested is None and profile == REAL_EXTRINSICS_CANDIDATE:
        return 30.0
    return resolve_camera_observation_pose(profile, requested)[1]


def _check_support_depth(scene_cfg, K, T_world_camera, depth):
    """Check optical Z on the unoccupied support panel, independent of parked objects."""
    import numpy as np

    geom = scene_cfg.workcell_geometry
    point = np.array([geom.front_edge_x_m + 0.25 * geom.depth_m,
                      geom.center_y_m, geom.support_height_m])
    R, origin = T_world_camera[:3, :3], T_world_camera[:3, 3]
    p = R.T @ (point - origin)
    if not np.isfinite(p).all() or p[2] <= 0:
        raise ValueError(f'Support reference behind camera or invalid: {p}')
    uv = (K @ p)[:2] / p[2]
    h, w = depth.shape
    if not (2 <= uv[0] < w - 2 and 2 <= uv[1] < h - 2):
        raise ValueError(f'Support reference outside image: {uv}')
    u, v = np.rint(uv).astype(int)
    patch = depth[v-1:v+2, u-1:u+2]
    if not np.isfinite(patch).all() or np.any(patch <= 0):
        raise ValueError('Invalid depth near support reference')
    # Use the rounded pixel ray. At a shallow angle half a pixel matters.
    ray = R @ np.linalg.solve(K, [u, v, 1.0])
    if not np.isfinite(ray).all() or ray[2] >= -1e-8:
        raise ValueError('Reference ray does not face down onto the support panel')
    expected_z = float((point[2] - origin[2]) / ray[2])
    measured_z = float(np.median(patch))
    if expected_z <= 0 or abs(measured_z - expected_z) >= 0.02:
        raise ValueError(f'Support Z-depth mismatch: {measured_z} vs {expected_z} m')
    return dict(reference='support_surface', point_world_m=point.tolist(),
                pixel_uv=uv.tolist(), expected_surface_z_m=expected_z,
                measured_surface_z_m=measured_z)


def run_check(demo, app, root, arm_speed_deg=None, observation_pose=None):
    import math
    import json
    import time
    import subprocess
    from dataclasses import asdict
    from datetime import datetime
    import numpy as np
    from PIL import Image
    from scipy.spatial.transform import Rotation
    import carb.input
    from pxr import UsdGeom
    from mobile_manipulator.control.arm_target import DEFAULT_ARM_TARGET_SPEED_RAD_S, validate_speed

    arm_speed_rad_s = validate_speed(DEFAULT_ARM_TARGET_SPEED_RAD_S if arm_speed_deg is None
                                     else math.radians(arm_speed_deg))
    arm_speed_deg = math.degrees(arm_speed_rad_s)

    wrist = demo.wrist_camera
    cfg = wrist.cfg
    camera = wrist.sensor
    sensor_identity = id(camera)
    out = root / 'generated/c1_camera' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    scene_name = (
        getattr(demo.scene.cfg, 'scene_id', getattr(demo.scene.cfg, 'name', 'custom'))
        if demo.scene.cfg is not None
        else 'empty'
    )
    report = dict(pass_test=False, scene=scene_name,
        configuration=asdict(cfg), audit=wrist.audit, captures={}, following={},
        arm_command_speed_deg_s=arm_speed_deg)
    start = time.monotonic()
    steps_start = demo.steps
    frames = []
    images = {}
    sample_state = {}
    sample_key = None
    bid = demo.robot.body_names.index(cfg.mount_body_name)
    offset = np.eye(4)
    offset[:3,3] = cfg.offset_position
    offset[:3,:3] = Rotation.from_quat(np.array(cfg.offset_quaternion_wxyz)[[1,2,3,0]]).as_matrix()
    expected_mount = wrist.mount_to_authored_optical @ offset
    report['T_mount_optical_expected'] = expected_mount.tolist()

    def matrix(pos, quat_wxyz):
        t = np.eye(4)
        t[:3,3] = pos
        t[:3,:3] = Rotation.from_quat(np.asarray(quat_wxyz)[[1,2,3,0]]).as_matrix()
        return t

    def delta(a, b):
        d = np.linalg.inv(a) @ b
        return dict(translation_m=float(np.linalg.norm(d[:3,3])),
                    rotation_deg=float(np.rad2deg(Rotation.from_matrix(d[:3,:3]).magnitude())))

    def check_frame():
        d = camera.data
        rgb = d.output['rgb'][0].cpu().numpy().copy()
        depth = d.output[cfg.depth_type][0,:,:,0].cpu().numpy().copy()
        if not (rgb.shape == (cfg.height, cfg.width, 3) and rgb.dtype == np.uint8):
            raise AssertionError((rgb.shape, rgb.dtype))
        if not (depth.shape == (cfg.height, cfg.width) and depth.dtype == np.float32):
            raise AssertionError((depth.shape, depth.dtype))
        if not (np.isfinite(rgb).all() and rgb.max() > 0 and (rgb.std() > 1)):
            raise AssertionError('Blank or invalid RGB image')
        if np.isnan(depth).any() or np.isneginf(depth).any():
            raise AssertionError('Depth contains NaN or negative infinity')
        valid = np.isfinite(depth) & (depth > 0) & (depth <= cfg.clipping_range[1])
        if not valid.any():
            raise AssertionError('No finite positive depth')
        K = d.intrinsic_matrices[0].cpu().numpy().copy()
        if not (K[0, 0] > 0 and K[1, 1] > 0 and (0 <= K[0, 2] < cfg.width) and (0 <= K[1, 2] < cfg.height)):
            raise AssertionError(f'Invalid intrinsics {K}')
        T = matrix(d.pos_w[0].cpu().numpy(), d.quat_w_ros[0].cpu().numpy())
        body = sample_state['mount']
        B = matrix(body[:3], body[3:7])
        measured = np.linalg.inv(B) @ T
        err = delta(expected_mount, measured)
        if not np.isfinite(T).all():
            raise AssertionError('Nonfinite camera pose')
        if not (err['translation_m'] < 2e-05 and err['rotation_deg'] < 0.01):
            raise AssertionError(('Camera not attached to wrist', err))
        return rgb,depth,valid,K,T,measured,err

    def advance(n, verify=False):
        nonlocal sample_key
        count = 0
        for _ in range(n):
            if not (app.is_running() and demo.sim.is_playing()):
                raise AssertionError('Simulation stopped during camera check')
            demo.step()
            key = (wrist.epoch,wrist.last_frame)
            if key != sample_key:
                # Camera is 30 Hz, physics is 120 Hz. Keep independent PhysX
                # reference poses at the SAME acquisition step as the image.
                sample_state['mount'] = demo.robot.data.body_state_w[0,bid,:7].cpu().numpy().copy()
                sample_state['base'] = demo.robot.data.root_state_w[0,:7].cpu().numpy().copy()
                sample_key = key
            else:
                continue
            if verify:
                # Verify only fresh sensor samples, not cached data between 30 Hz updates.
                check_frame()
                frames.append([wrist.epoch,wrist.last_frame,wrist.sample_time_s])
                count += 1
        return count

    def capture(label, reference=False):
        fresh = advance(24, verify=True)
        if not (fresh >= 5):
            raise AssertionError('Expected at least 5 new frames in 24 physics steps')
        rgb,depth,valid,K,T,relative,err = check_frame()
        Image.fromarray(rgb).save(out / f'rgb_{label}.png')
        np.save(out / f'depth_{label}.npy', depth)
        np.save(out / f'depth_valid_{label}.npy', valid)
        # Display-only logarithmic grayscale, invalid black; raw metres stay in NPY.
        view = np.zeros(depth.shape, dtype=np.uint8)
        view[valid] = np.clip(255*(1-np.log1p(depth[valid])/np.log1p(cfg.clipping_range[1])),1,255).astype(np.uint8)
        Image.fromarray(view).save(out / f'depth_{label}.png')
        base = sample_state['base']
        row = dict(rgb_shape=list(rgb.shape),rgb_dtype=str(rgb.dtype),depth_shape=list(depth.shape),
            depth_dtype=str(depth.dtype),depth_unit='m',depth_finite_range_m=[float(depth[valid].min()),float(depth[valid].max())],
            K=K.tolist(),T_world_camera=T.tolist(),T_base_camera=(np.linalg.inv(matrix(base[:3],base[3:7]))@T).tolist(),
            T_mount_camera=relative.tolist(),mount_error=err,
            epoch=wrist.epoch,frame=wrist.last_frame,simulation_sample_time_s=wrist.sample_time_s)
        if reference:
            row['reference_depth_sanity'] = _check_support_depth(demo.scene.cfg, K, T, depth)
        report['captures'][label]=row
        images[label]=(rgb,depth)
        print('C1_CAPTURE',label,json.dumps(row),flush=True)
        return T

    def compare(a,b):
        ar,ad=images[a];br,bd=images[b]
        valid=np.isfinite(ad)&np.isfinite(bd)&(ad>0)&(bd>0)
        row=delta(np.array(report['captures'][a]['T_world_camera']),np.array(report['captures'][b]['T_world_camera']))
        row['rgb_mean_abs_delta']=float(np.abs(ar.astype(float)-br.astype(float)).mean())
        row['depth_mean_abs_delta_m']=float(np.abs(ad[valid]-bd[valid]).mean())
        if not (row['translation_m'] > 0.005 or row['rotation_deg'] > 1):
            raise AssertionError(('Camera failed to follow motion', row))
        if not (row['rgb_mean_abs_delta'] > 0.1 and row['depth_mean_abs_delta_m'] > 0.001):
            raise AssertionError(row)
        report['following'][a+'_to_'+b]=row

    def cli(script,*args):
        p=subprocess.run([sys.executable,str(root/'launch/control'/script),*map(str,args)],capture_output=True,text=True,timeout=10)
        if p.returncode != 0:
            raise AssertionError((p.stdout, p.stderr))
        if not json.loads(p.stdout)['ok']:
            raise AssertionError((script, p.stdout))

    def move_arm(q):
        cli('send_arm_target.py','--rad',*q,'--max-speed-deg-s',arm_speed_deg)
        advance(1)  # Let the main loop accept the queued command.
        for _ in range(3600):
            if demo.arm_command.state == 'HOLD':
                break
            advance(1)
        else:
            raise AssertionError('Arm observation command did not complete')
        advance(240)

    provider=carb.input.acquire_input_provider();E=carb.input.KeyboardEventType;Kbd=carb.input.KeyboardInput
    def emit(key,kind):
        provider.buffer_keyboard_key_event(demo.keyboard.keyboard,kind,getattr(Kbd,key),0)
        demo.sim.render()

    try:
        if not camera.is_initialized:
            raise AssertionError('Camera was not initialized')
        if not (demo.sim.stage.GetPrimAtPath(cfg.prim_path).IsA(UsdGeom.Camera)):
            raise AssertionError(f'Missing camera prim {cfg.prim_path}')
        if not (abs(wrist.audit['stage_meters_per_unit'] - 1.0) < 1e-09):
            raise AssertionError('Stage units must be metres')
        # SimulationContext.reset already renders twice for Replicator; allow
        # physics/render settling before assessing the first sensor frame.
        advance(360)
        home = capture('home')
        if demo.scene.cfg is None:
            report['empty_camera_output_pass']=True
        else:
            # Explicit safe joint-space observation pose; no IK and no home edit.
            q = demo.arm_home[0].cpu().numpy().copy()
            q[4] = np.deg2rad(_observation_joint5_deg(cfg.profile, observation_pose))
            report['observation_joint_target_rad']=q.tolist()
            move_arm(q)
            capture('initial',reference=True)  # initial observation pose, not robot home
            q[0]+=np.deg2rad(5)
            move_arm(q)
            capture('arm_moved',reference=True)
            compare('initial','arm_moved')
            emit('I',E.KEY_PRESS)
            if not (demo.keyboard.command()[0] > 0):
                raise AssertionError('Forward keyboard command was not received')
            advance(30)
            emit('I',E.KEY_RELEASE)
            advance(240)
            capture('base_moved',reference=True)
            compare('arm_moved','base_moved')
            stable = delta(np.array(report['captures']['arm_moved']['T_base_camera']),
                           np.array(report['captures']['base_moved']['T_base_camera']))
            if not (stable['translation_m'] < 0.001 and stable['rotation_deg'] < 0.05):
                raise AssertionError(stable)
            report['base_follow_arm_relative_stability']=stable
            cli('send_gripper_target.py',0)
            advance(360)
            if not (abs(float(demo.robot.data.joint_pos[0, demo.gripper.joint_ids[0]]) - demo.gripper.joint_target) < 0.02):
                raise AssertionError('Gripper did not reach the commanded position')
            report['gripper_control_pass']=True
        for source in ('keyboard','socket'):
            epoch=wrist.epoch
            if source=='keyboard':emit('R',E.KEY_PRESS);emit('R',E.KEY_RELEASE)
            else:
                cli('send_arm_target.py','--rad',*demo.arm_home[0].cpu().numpy(),'--max-speed-deg-s',arm_speed_deg)
                advance(5)
                cli('send_runtime_command.py','reset')
            advance(360)
            pose=capture('reset_'+source)
            err=delta(home,pose)
            if not (err['translation_m'] < 0.01 and err['rotation_deg'] < 1.0):
                raise AssertionError(err)
            if not (wrist.epoch > epoch and wrist.last_frame > 5 and (id(wrist.sensor) == sensor_identity)):
                raise AssertionError(f'Camera did not resume on the same sensor after {source} reset')
            report[source+'_reset']=dict(pass_test=True,pose_error=err,same_sensor=True)
        report['pass_test']=True
    finally:
        report['performance']=dict(steps=demo.steps-steps_start,wall_seconds=time.monotonic()-start,
            steps_per_wall_second=(demo.steps-steps_start)/(time.monotonic()-start),
            note='Physics dt=1/120 unchanged; throughput is not real-time sensor FPS')
        report['fresh_frame_checks']=len(frames)
        np.save(out/'frame_timestamps.npy',np.asarray(frames))
        (out/'camera_metadata.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        print('C1_CAMERA_RESULT',report['pass_test'],str(out),flush=True)


if __name__=='__main__':
    import runpy
    sys.path.insert(0,str(ROOT))
    sys.argv=[str(ROOT/'launch/mobile_manipulator_gui.py'),'--scene','open_table_50',
              '--enable_cameras','--camera-check',*sys.argv[1:]]
    runpy.run_path(sys.argv[0],run_name='__main__')
