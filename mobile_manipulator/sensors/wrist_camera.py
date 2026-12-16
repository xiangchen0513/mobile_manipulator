"""One co-located RGB/Z-depth pinhole sensor on the existing optical frame."""
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics
from isaaclab.sensors import Camera, CameraCfg
import isaaclab.sim as sim_utils
from mobile_manipulator.config.camera_cfg import WRIST_CAMERA_CFG


class WristCamera:
    def __init__(self, stage, cfg=WRIST_CAMERA_CFG):
        self.profile_frame_audit = {}
        if cfg.T_gripper_camera is not None:
            robot = stage.GetPrimAtPath('/World/Robot')
            frames = [p for p in Usd.PrimRange(robot) if p.GetName() == cfg.calibration_gripper_frame]
            if len(frames) != 1:
                raise RuntimeError(
                    f'Expected one calibrated gripper frame {cfg.calibration_gripper_frame!r}, found '
                    f'{[str(p.GetPath()) for p in frames]}'
                )
            mount = stage.GetPrimAtPath('/World/Robot/' + cfg.mount_body_name)
            if not mount.IsValid():
                raise RuntimeError(f'Missing camera mount body: {cfg.mount_body_name}')
            cache = UsdGeom.XformCache()
            # USD Gf uses row-vector matrices; transpose the relative result into T_parent_child.
            T_mount_gripper = np.asarray(
                cache.GetLocalToWorldTransform(frames[0])
                * cache.GetLocalToWorldTransform(mount).GetInverse()
            ).T
            T_gripper_camera = np.asarray(cfg.T_gripper_camera, dtype=float).reshape(4, 4)
            T_mount_camera = T_mount_gripper @ T_gripper_camera
            q_xyzw = Rotation.from_matrix(T_mount_camera[:3, :3]).as_quat()
            cfg = replace(
                cfg,
                offset_position=tuple(float(v) for v in T_mount_camera[:3, 3]),
                offset_quaternion_wxyz=tuple(float(v) for v in q_xyzw[[3, 0, 1, 2]]),
            )
            self.profile_frame_audit = {
                'calibration_frame_path': str(frames[0].GetPath()),
                'mount_body_path': str(mount.GetPath()),
                'T_mount_gripper': T_mount_gripper.tolist(),
                'T_gripper_camera': T_gripper_camera.tolist(),
                'T_camera_gripper_inverse_not_applied': np.linalg.inv(T_gripper_camera).tolist(),
                'T_mount_camera_candidate': T_mount_camera.tolist(),
            }
        self.cfg = cfg
        parent = stage.GetPrimAtPath(cfg.parent_path)
        if not parent.IsValid():
            raise RuntimeError(f'Missing authored camera optical frame: {cfg.parent_path}')
        robot = stage.GetPrimAtPath('/World/Robot')
        prims = list(Usd.PrimRange(robot))
        existing = [str(p.GetPath()) for p in prims if p.IsA(UsdGeom.Camera)]
        if existing:
            raise RuntimeError(f'Unexpected existing robot camera(s): {existing}')
        self.audit = dict(classification='CAMERA_FRAME_PRESENT_NO_SENSOR', profile=cfg.profile,
            profile_frame_mapping=self.profile_frame_audit, existing_sensors=existing,
            stage_meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
            frames=[dict(path=str(p.GetPath()), type=p.GetTypeName(),
                         rigid_body=p.HasAPI(UsdPhysics.RigidBodyAPI),
                         local_matrix_usd_row_vectors=np.array(UsdGeom.Xformable(p).GetLocalTransformation()).tolist())
                    for p in prims if 'camera' in p.GetName() and p.IsA(UsdGeom.Xform)])
        # Static local transform used for independent PhysX-body following checks.
        cache = UsdGeom.XformCache()
        mount = stage.GetPrimAtPath('/World/Robot/' + cfg.mount_body_name)
        relative = cache.GetLocalToWorldTransform(parent) * cache.GetLocalToWorldTransform(mount).GetInverse()
        self.mount_to_authored_optical = np.array(relative).T
        spawn_cfg = sim_utils.PinholeCameraCfg(
            focal_length=cfg.focal_length,
            horizontal_aperture=cfg.horizontal_aperture,
            clipping_range=cfg.clipping_range,
        )
        if cfg.intrinsics_override is not None:
            spawn_cfg = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=list(cfg.intrinsics_override),
                width=cfg.width,
                height=cfg.height,
                clipping_range=cfg.clipping_range,
                focal_length=cfg.focal_length,
            )
        data_types = ['rgb', cfg.depth_type, *getattr(cfg, 'extra_data_types', ())]
        cam_kwargs = {}
        if 'instance_id_segmentation_fast' in data_types:
            cam_kwargs['colorize_instance_id_segmentation'] = False
        self.sensor = Camera(CameraCfg(prim_path=cfg.prim_path,
            update_period=cfg.update_period, width=cfg.width, height=cfg.height,
            data_types=data_types, update_latest_camera_pose=True,
            depth_clipping_behavior=cfg.depth_clipping_behavior,
            offset=CameraCfg.OffsetCfg(pos=cfg.offset_position, rot=cfg.offset_quaternion_wxyz,
                                       convention=cfg.convention),
            spawn=spawn_cfg, **cam_kwargs))
        self.time_s = 0.
        self.sample_time_s = None
        self.epoch = 0
        self.last_frame = -1

    def reset(self):
        # Keep the same sensor/render product; invalidate frames after robot reset.
        self.sensor.reset()
        self.epoch += 1
        self.last_frame = -1
        self.sample_time_s = None

    def update(self, dt):
        # Caller has already done physics step(render=True) and robot.update(dt).
        self.time_s += dt
        self.sensor.update(dt)
        data = self.sensor.data  # lazy buffer refresh honors configured update_period
        frame = int(self.sensor.frame[0])
        if frame != self.last_frame:
            self.sample_time_s = self.time_s
            self.last_frame = frame
        return data
