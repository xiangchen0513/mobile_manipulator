"""Deterministic G1-surrogate mimic engineering settings; never change drives."""
import hashlib
from pxr import Usd, UsdPhysics, UsdGeom
from mobile_manipulator.config.gripper_control_cfg import GRIPPER_CONTROL_CFG


def snapshot(stage):
    properties = {}
    bodies = {}
    joints = []
    roots = []
    mounts = {}
    for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        path = str(p.GetPath())
        properties[path+'/@type'] = p.GetTypeName()
        properties[path+'/@schemas'] = str(p.GetAppliedSchemas())
        for a in p.GetAttributes():
            properties[path+'/'+a.GetName()] = hashlib.sha256(str(a.Get()).encode()).hexdigest()
        for r in p.GetRelationships():
            properties[path+'/'+r.GetName()] = str(r.GetTargets())
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies[path] = UsdPhysics.MassAPI(p).GetMassAttr().Get()
        if p.IsA(UsdPhysics.Joint): joints.append(path)
        if p.HasAPI(UsdPhysics.ArticulationRootAPI): roots.append(path)
        if p.GetName() in ('xarm_link_base', 'xarm_link1', 'base_link'):
            mounts[path] = str(UsdGeom.XformCache().GetLocalToWorldTransform(p))
    return dict(properties=properties, rigid_body_masses=bodies, body_count=len(bodies),
                joint_count=len(joints), articulation_roots=roots, mount_transforms=mounts,
                explicit_mass_sum=sum(x for x in bodies.values() if x is not None))


def configure_gripper_mimic(stage):
    """Only ten existing mimic attributes may differ. Caller owns save/export."""
    cfg = GRIPPER_CONTROL_CFG
    before = snapshot(stage)
    joints = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)}
    expected_changes = set()
    readback = {}
    for name in cfg.follower_joint_names:
        p = joints[name]
        assert 'PhysxMimicJointAPI:rotX' in p.GetAppliedSchemas()
        assert p.GetRelationship('physxMimicJoint:rotX:referenceJoint').GetTargets()[0].name == cfg.driver_joint_name
        assert p.GetAttribute('physxMimicJoint:rotX:gearing').Get() == -1
        assert p.GetAttribute('physxMimicJoint:rotX:offset').Get() == 0
        assert not any(s.startswith('PhysicsDriveAPI:') for s in p.GetAppliedSchemas())
        readback[name] = {}
        for key, value in [('naturalFrequency', cfg.mimic_natural_frequency), ('dampingRatio', cfg.mimic_damping_ratio)]:
            attr = p.GetAttribute('physxMimicJoint:rotX:'+key)
            assert attr.IsValid() and attr.Set(value)
            assert attr.Get() == value
            readback[name][key] = attr.Get()
            expected_changes.add(str(p.GetPath())+'/'+attr.GetName())
    after = snapshot(stage)
    changed = {k for k in before['properties'].keys() | after['properties'].keys()
               if before['properties'].get(k) != after['properties'].get(k)}
    assert changed <= expected_changes, changed - expected_changes
    assert {k:v for k,v in before.items() if k!='properties'} == {k:v for k,v in after.items() if k!='properties'}
    return dict(before=before, after=after, changed_properties=sorted(changed),
                allowed_properties=sorted(expected_changes), readback=readback,
                scope='Simulation engineering coupling, not real G2 stiffness/damping', pass_test=True)
