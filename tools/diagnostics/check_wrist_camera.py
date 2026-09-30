"""C1 GUI RGB-D/follow/reset validation; no detection, IK, grasp or point cloud."""
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / 'mobile_manipulator/project_paths.py').is_file())


def run_check(demo, app, root, arm_speed_deg=None):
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
    report = dict(pass_test=False, scene='tabletop40' if demo.scene.cfg else 'empty',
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
        assert rgb.shape == (cfg.height,cfg.width,3) and rgb.dtype == np.uint8, (rgb.shape,rgb.dtype)
        assert depth.shape == (cfg.height,cfg.width) and depth.dtype == np.float32
        assert np.isfinite(rgb).all() and rgb.max()>0 and rgb.std()>1
        assert not np.isnan(depth).any() and not np.isneginf(depth).any()
        valid = np.isfinite(depth) & (depth > 0) & (depth <= cfg.clipping_range[1])
        assert valid.any(), 'No finite positive depth'
        K = d.intrinsic_matrices[0].cpu().numpy().copy()
        assert K[0,0]>0 and K[1,1]>0 and 0<=K[0,2]<cfg.width and 0<=K[1,2]<cfg.height
        T = matrix(d.pos_w[0].cpu().numpy(), d.quat_w_ros[0].cpu().numpy())
        body = sample_state['mount']
        B = matrix(body[:3], body[3:7])
        measured = np.linalg.inv(B) @ T
        err = delta(expected_mount, measured)
        assert np.isfinite(T).all()
        assert err['translation_m']<2e-5 and err['rotation_deg']<.01, ('Camera not attached to wrist',err)
        return rgb,depth,valid,K,T,measured,err

    def advance(n, verify=False):
        nonlocal sample_key
        count = 0
        for _ in range(n):
            assert app.is_running() and demo.sim.is_playing()
            demo.step()
            key = (wrist.epoch,wrist.last_frame)
            if key != sample_key:
                # Camera is 30 Hz, physics is 120 Hz. Keep independent PhysX
                # reference poses at the SAME acquisition step as the image.
                sample_state['mount'] = demo.robot.data.body_state_w[0,bid,:7].cpu().numpy().copy()
                sample_state['base'] = demo.robot.data.root_state_w[0,:7].cpu().numpy().copy()
                if demo.scene.target is not None:
                    sample_state['target'] = demo.scene.target.data.root_pos_w[0].cpu().numpy().copy()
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
        assert advance(24, verify=True)>=5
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
        if reference and demo.scene.target is not None:
            # One known scene point is a camera projection/unit check, NOT an
            # annotation overlay, detector, segmentation or visibility metric.
            point = np.r_[sample_state['target'],1]
            p = (np.linalg.inv(T)@point)[:3]
            assert p[2]>0, 'Tabletop reference point behind observation camera'
            uv = K@p; uv=uv[:2]/uv[2]
            u,v = np.rint(uv).astype(int)
            assert 2<=u<cfg.width-2 and 2<=v<cfg.height-2, ('Reference not in view',uv)
            patch=depth[v-1:v+2,u-1:u+2]
            assert np.isfinite(patch).all() and np.all(patch>0)
            measured_z=float(np.median(patch))
            assert abs(measured_z-p[2])<.08, ('Reference depth inconsistent with metre Z-depth',measured_z,p)
            row['reference_depth_sanity']=dict(pixel_uv=uv.tolist(),expected_center_z_m=float(p[2]),
                                               measured_surface_z_m=measured_z)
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
        assert row['translation_m']>.005 or row['rotation_deg']>1
        assert row['rgb_mean_abs_delta']>.1 and row['depth_mean_abs_delta_m']>.001,row
        report['following'][a+'_to_'+b]=row

    def cli(script,*args):
        p=subprocess.run([sys.executable,str(root/'launch/control'/script),*map(str,args)],capture_output=True,text=True,timeout=10)
        assert p.returncode==0,(p.stdout,p.stderr)
        assert json.loads(p.stdout)['ok']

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
        assert camera.is_initialized
        assert demo.sim.stage.GetPrimAtPath(cfg.prim_path).IsA(UsdGeom.Camera)
        assert abs(wrist.audit['stage_meters_per_unit']-1.)<1e-9
        # SimulationContext.reset already renders twice for Replicator; allow
        # physics/render settling before assessing the first sensor frame.
        advance(360)
        home = capture('home')
        if demo.scene.cfg is None:
            report['empty_camera_output_pass']=True
        else:
            # Explicit safe joint-space observation pose; no IK and no home edit.
            q=demo.arm_home[0].cpu().numpy().copy();q[4]=np.deg2rad(40)
            report['observation_joint_target_rad']=q.tolist()
            move_arm(q)
            capture('initial',reference=True)  # initial observation pose, not robot home
            q[0]+=np.deg2rad(5)
            move_arm(q)
            capture('arm_moved',reference=True)
            compare('initial','arm_moved')
            emit('I',E.KEY_PRESS)
            assert demo.keyboard.command()[0]>0
            advance(30)
            emit('I',E.KEY_RELEASE)
            advance(240)
            capture('base_moved',reference=True)
            compare('arm_moved','base_moved')
            stable = delta(np.array(report['captures']['arm_moved']['T_base_camera']),
                           np.array(report['captures']['base_moved']['T_base_camera']))
            assert stable['translation_m']<.001 and stable['rotation_deg']<.05, stable
            report['base_follow_arm_relative_stability']=stable
            cli('send_gripper_target.py',0)
            advance(360)
            assert abs(float(demo.robot.data.joint_pos[0,demo.gripper.joint_ids[0]])-demo.gripper.joint_target)<.02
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
            assert err['translation_m']<.01 and err['rotation_deg']<1.,err
            assert wrist.epoch>epoch and wrist.last_frame>5 and id(wrist.sensor)==sensor_identity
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
    sys.argv=[str(ROOT/'launch/mobile_manipulator_gui.py'),'--scene','tabletop40',
              '--enable_cameras','--camera-check',*sys.argv[1:]]
    runpy.run_path(sys.argv[0],run_name='__main__')
