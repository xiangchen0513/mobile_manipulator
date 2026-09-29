"""One co-located RGB/Z-depth pinhole sensor on the existing optical frame."""
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from isaaclab.sensors import Camera, CameraCfg
import isaaclab.sim as sim_utils
from mobile_manipulator.config.camera_cfg import WRIST_CAMERA_CFG


class WristCamera:
    def __init__(self, stage, cfg=WRIST_CAMERA_CFG):
        self.cfg = cfg
        parent = stage.GetPrimAtPath(cfg.parent_path)
        if not parent.IsValid():
            raise RuntimeError(f'Missing authored camera optical frame: {cfg.parent_path}')
        robot = stage.GetPrimAtPath('/World/Robot')
        prims = list(Usd.PrimRange(robot))
        existing = [str(p.GetPath()) for p in prims if p.IsA(UsdGeom.Camera)]
        if existing:
            raise RuntimeError(f'Unexpected existing robot camera(s): {existing}')
        self.audit = dict(classification='CAMERA_FRAME_PRESENT_NO_SENSOR', existing_sensors=existing,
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
        self.sensor = Camera(CameraCfg(prim_path=cfg.prim_path,
            update_period=cfg.update_period, width=cfg.width, height=cfg.height,
            data_types=['rgb', cfg.depth_type], update_latest_camera_pose=True,
            depth_clipping_behavior=cfg.depth_clipping_behavior,
            offset=CameraCfg.OffsetCfg(pos=cfg.offset_position, rot=cfg.offset_quaternion_wxyz,
                                       convention=cfg.convention),
            spawn=sim_utils.PinholeCameraCfg(focal_length=cfg.focal_length,
                horizontal_aperture=cfg.horizontal_aperture, clipping_range=cfg.clipping_range)))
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
