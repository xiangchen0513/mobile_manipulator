"""Normal-only wheel support for the nominal holonomic planar base.

Apply after spawning ground/robot, before sim.reset(). Never save the stage into
an asset. Fixed cylinders provide geometry and normal support, not mecanum traction.
"""
from dataclasses import dataclass
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema


@dataclass(frozen=True)
class PlanarSupportCfg:
    ground_path: str = '/World/Ground'
    material_path: str = '/World/Materials/PlanarWheelSupport'


def configure_planar_support(stage, wheel_paths, cfg=PlanarSupportCfg()):
    """Retain ground visuals and one Plane; bind four support cylinders only."""
    if len(wheel_paths) != 4 or len(set(wheel_paths.values())) != 4:
        raise ValueError('Exactly four distinct wheel support colliders required')
    ground = stage.GetPrimAtPath(cfg.ground_path)
    colliders = [p for p in Usd.PrimRange(ground) if p.HasAPI(UsdPhysics.CollisionAPI)]
    planes = [p for p in colliders if p.GetTypeName() == 'Plane']
    if len(planes) != 1:
        raise ValueError('Ground must contain exactly one native Plane collider')
    for p in colliders:
        UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(p == planes[0])
    mat = UsdShade.Material.Define(stage, cfg.material_path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(0.)
    api.CreateDynamicFrictionAttr(0.)
    api.CreateRestitutionAttr(0.)
    px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
    px.CreateFrictionCombineModeAttr('min')
    px.CreateRestitutionCombineModeAttr('average')
    for path in wheel_paths.values():
        p = stage.GetPrimAtPath(path)
        if not p.IsA(UsdGeom.Cylinder) or not p.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError(f'Not a support Cylinder collider: {path}')
        UsdShade.MaterialBindingAPI.Apply(p).Bind(
            mat, bindingStrength='strongerThanDescendants', materialPurpose='physics')


def audit_planar_support(stage, wheel_paths, cfg=PlanarSupportCfg()):
    """Read initialized PhysX material bindings, then evaluate its combine rule.

    PhysX exposes material paths, not a direct pair-mu getter. Check actual runtime
    bindings (including scene fallback), read their parameters and fail closed if
    the resulting pair is nonzero. Contact identity/impulses are verified separately.
    """
    import omni.physx
    unit = omni.physx.get_physxunittests_interface()
    def material(path):
        paths = list(unit.get_materials_paths(path))
        if len(paths) != 1:
            raise RuntimeError(f'Expected one runtime material for {path}: {paths}')
        p = stage.GetPrimAtPath(paths[0])
        api = UsdPhysics.MaterialAPI(p)
        px = PhysxSchema.PhysxMaterialAPI(p)
        return dict(path=str(paths[0]), static=api.GetStaticFrictionAttr().Get(),
                    dynamic=api.GetDynamicFrictionAttr().Get(), restitution=api.GetRestitutionAttr().Get(),
                    combine=px.GetFrictionCombineModeAttr().Get() or 'average')
    ground = []
    for p in Usd.PrimRange(stage.GetPrimAtPath(cfg.ground_path)):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            ground.append(dict(path=str(p.GetPath()), shape_type=p.GetTypeName(),
                               collisionEnabled=UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()))
    enabled = [g for g in ground if g['collisionEnabled']]
    assert len(enabled) == 1 and enabled[0]['shape_type'] == 'Plane', ground
    gm = material(enabled[0]['path'])
    rank = {'average': 0, 'min': 1, 'multiply': 2, 'max': 3}
    combine = {'average': lambda a,b:(a+b)/2, 'min': min, 'multiply': lambda a,b:a*b, 'max': max}
    pairs = []
    for name, path in wheel_paths.items():
        wm = material(path)
        assert wm['path'] == cfg.material_path and wm['combine'] == 'min', wm
        mode = max((wm['combine'], gm['combine']), key=rank.__getitem__)
        pair = dict(wheel=name, collider=path, ground=enabled[0]['path'], wheel_material=wm,
                    ground_material=gm, combine=mode,
                    effective_static=combine[mode](wm['static'], gm['static']),
                    effective_dynamic=combine[mode](wm['dynamic'], gm['dynamic']))
        assert pair['effective_static'] == pair['effective_dynamic'] == 0., pair
        assert wm['restitution'] == gm['restitution'] == 0., pair
        pairs.append(pair)
    return dict(ground_colliders=ground, enabled_ground_collider_count=len(enabled),
                effective_pairs=pairs, runtime_stats=unit.get_physics_stats(),
                evidence='PhysX runtime material paths + material parameters + PxCombineMode rule; contact impulses checked per phase',
                identity_note='Contact handles are stage-scoped collider/actor identities, not C++ pointers. Disabled mesh may remain registered in PhysX statistics.')
