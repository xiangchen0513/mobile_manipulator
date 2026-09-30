"""Spawn only scene objects; caller owns ground, robot, support and simulation."""
from isaaclab.assets import RigidObject, RigidObjectCfg
import isaaclab.sim as sim_utils
from pxr import UsdGeom


class TabletopScene:
    def __init__(self, stage, cfg):
        self.cfg = cfg
        self.target = None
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
            static_box(obstacle.path, obstacle.size, obstacle.position, obstacle.diffuse_color)

    def reset(self):
        if self.target is not None:
            self.target.write_root_state_to_sim(self.target.data.default_root_state.clone())
            self.target.reset()

    def update(self, dt):
        if self.target is not None:
            self.target.update(dt)
