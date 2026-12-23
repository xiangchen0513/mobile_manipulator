"""Spawn only scene objects; caller owns ground, robot, support and simulation."""
from isaaclab.assets import RigidObject, RigidObjectCfg
import isaaclab.sim as sim_utils
from pxr import UsdGeom


class TabletopScene:
    def __init__(self, stage, cfg):
        self.cfg = cfg
        self.target = None
        self.occluder = None
        if cfg is None:
            return  # Empty preserves the original stage exactly.
        UsdGeom.Xform.Define(stage, '/World/Scene')
        UsdGeom.Xform.Define(stage, cfg.table_path)
        material = sim_utils.RigidBodyMaterialCfg(
            static_friction=cfg.static_friction, dynamic_friction=cfg.dynamic_friction,
            restitution=cfg.restitution)

        def static_box(path, size, position, color=(.48, .32, .18)):
            box = sim_utils.CuboidCfg(size=size, collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=material,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))
            box.func(path, box, translation=position)

        static_box(cfg.table_path + '/Top',
                   (cfg.table_depth, cfg.table_width, cfg.tabletop_thickness), cfg.table_center)
        leg_height = cfg.table_height - cfg.tabletop_thickness
        offset = cfg.leg_inset + cfg.leg_width / 2
        for i, x in enumerate((cfg.table_front_edge_x + offset,
                               cfg.table_front_edge_x + cfg.table_depth - offset)):
            for j, y in enumerate((cfg.table_center_y - cfg.table_width / 2 + offset,
                                   cfg.table_center_y + cfg.table_width / 2 - offset)):
                static_box(f'{cfg.table_path}/Leg_{i}_{j}',
                           (cfg.leg_width, cfg.leg_width, leg_height), (x, y, leg_height / 2))
        self.target = RigidObject(RigidObjectCfg(prim_path=cfg.target_path,
            spawn=sim_utils.CuboidCfg(size=cfg.target_size,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=cfg.target_mass),
                collision_props=sim_utils.CollisionPropertiesCfg(), physics_material=material,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.85, .12, .06))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=cfg.target_position)))
        if cfg.occluder is not None:
            obstacle = cfg.occluder
            self.occluder = RigidObject(RigidObjectCfg(prim_path=obstacle.path,
                spawn=sim_utils.CuboidCfg(size=obstacle.size,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        rigid_body_enabled=True, kinematic_enabled=False, disable_gravity=False),
                    # PhysX 根据均匀 cuboid 的质量和几何计算惯量。
                    mass_props=sim_utils.MassPropertiesCfg(mass=obstacle.mass),
                    collision_props=sim_utils.CollisionPropertiesCfg(), physics_material=material,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=obstacle.diffuse_color)),
                init_state=RigidObjectCfg.InitialStateCfg(pos=obstacle.spawn_position)))

    def reset(self, *, target_pose=None, occluder_pose=None):
        overrides = ((self.target, target_pose), (self.occluder, occluder_pose))
        for obj, pose in overrides:
            if obj is not None:
                state = obj.data.default_root_state.clone()
                if pose is not None:
                    vals = list(pose)
                    if len(vals) == 3:
                        state[:, :3] = state.new_tensor([vals])
                        state[:, 3:7] = state.new_tensor([[1., 0., 0., 0.]])
                    elif len(vals) == 7:
                        state[:, :7] = state.new_tensor([vals])
                    else:
                        raise ValueError(f'Expected 3D pos or 7D [x,y,z,qw,qx,qy,qz], got len={len(vals)}')
                state[:, 7:] = 0.
                obj.write_root_state_to_sim(state)
                obj.reset()
                obj.update(0.)

    def update(self, dt):
        for obj in (self.target, self.occluder):
            if obj is not None:
                obj.update(dt)

    def collision_body_poses(self):
        """供既有 collider OBB 使用的实际刚体姿态；不读取可能滞后的 USD world pose。"""
        from mobile_manipulator.scene.collision_geometry import pose_matrix
        poses = {}
        for obj in (self.target, self.occluder):
            if obj is not None:
                state = obj.data.root_state_w[0].detach().cpu().numpy()
                name = obj.cfg.prim_path.rsplit('/', 1)[-1]
                poses[name] = pose_matrix(state[:3], state[3:7])
        return poses
