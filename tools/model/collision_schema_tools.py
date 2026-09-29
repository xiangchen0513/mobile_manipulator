"""Explicit schema audit and narrowly scoped merged support-collider postprocess."""
import json
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema

WHEELS=('front_left_link','front_right_link','back_left_link','back_right_link')

def support_prims(MOBILE_MANIPULATOR_ROOT,stage):
    mapping=json.loads((MOBILE_MANIPULATOR_ROOT/'generated/merge_fixed_frame_validation_v02.json').read_text())
    result={}
    for row in mapping['geometry']:
        if not row['pass']: raise ValueError('Geometry correspondence not validated')
        for name in ('base_link',*WHEELS):
            if f'/{name}/collisions/' in row['unmerged'] and row['type']==('Cube' if name=='base_link' else 'Cylinder'):
                p=stage.GetPrimAtPath(row['merged']);assert p and p.GetTypeName()==row['type']
                assert name not in result
                result[name]=p
    assert len(result)==5,result
    return result

def describe(p):
    c=UsdPhysics.CollisionAPI(p);m=UsdPhysics.MeshCollisionAPI(p)
    return dict(path=str(p.GetPath()),type=p.GetTypeName(),applied_schemas=list(p.GetAppliedSchemas()),
                collision_api=p.HasAPI(UsdPhysics.CollisionAPI),collision_enabled=c.GetCollisionEnabledAttr().Get() if c else None,
                mesh_collision_api=p.HasAPI(UsdPhysics.MeshCollisionAPI),approximation=m.GetApproximationAttr().Get() if m else None,
                physx_collision_api=p.HasAPI(PhysxSchema.PhysxCollisionAPI),mesh_merge_api=p.HasAPI(PhysxSchema.PhysxMeshMergeCollisionAPI),
                parent_path=str(p.GetParent().GetPath()),parent_applied_schemas=list(p.GetParent().GetAppliedSchemas()),
                is_instance=p.IsInstance(),is_instance_proxy=p.IsInstanceProxy(),instanceable=p.IsInstanceable())

def audit(MOBILE_MANIPULATOR_ROOT,stage):
    supports=support_prims(MOBILE_MANIPULATOR_ROOT,stage)
    parents=[]
    for p in stage.Traverse():
        if p.HasAPI(PhysxSchema.PhysxMeshMergeCollisionAPI):
            coll=PhysxSchema.PhysxMeshMergeCollisionAPI(p).GetCollisionMeshesCollectionAPI()
            query=coll.ComputeMembershipQuery()
            # Default ComputeIncludedPaths traversal omits instance proxies.
            members=[q.GetPath() for q in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()) if query.IsPathIncluded(q.GetPath())]
            row=describe(p);row.update(includes=[str(x) for x in coll.GetIncludesRel().GetTargets()],
                                      excludes=[str(x) for x in coll.GetExcludesRel().GetTargets()],
                                      expansion_rule=coll.GetExpansionRuleAttr().Get(),
                                      members=[dict(path=str(x),type=stage.GetPrimAtPath(x).GetTypeName()) for x in sorted(members) if stage.GetPrimAtPath(x)])
            parents.append(row)
    meshes=[]
    for p in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Mesh) and '/collisions/' in str(p.GetPath()) and any(f'/{n}/' in str(p.GetPath()) for n in ('xarm_link1','xarm_link6')):
            meshes.append(describe(p))
    return dict(support_primitives={n:describe(p) for n,p in supports.items()},mesh_controls=meshes,mesh_merge_parents=parents)

def postprocess_merged_primitive_colliders(MOBILE_MANIPULATOR_ROOT,source,output):
    """New override layer: exclude exactly five supports from merge; enable direct collision."""
    assert not output.exists(),f'Refusing overwrite: {output}'
    source_stage=Usd.Stage.Open(str(source))
    before=audit(MOBILE_MANIPULATOR_ROOT,source_stage)
    (MOBILE_MANIPULATOR_ROOT/'generated/collision_schema_audit_v02_merged.json').write_text(json.dumps(before,indent=2)+'\n')
    assert all(not r['collision_api'] for r in before['support_primitives'].values())
    stage=Usd.Stage.CreateNew(str(output))
    # Relative sublayer retains source asset and its reference resolution without edits.
    stage.GetRootLayer().subLayerPaths=[source.name]
    stage.SetDefaultPrim(stage.GetPrimAtPath(source_stage.GetDefaultPrim().GetPath()))
    supports=support_prims(MOBILE_MANIPULATOR_ROOT,stage)
    deinstanced=[]
    for p in supports.values():
        if p.IsInstanceProxy():
            owner=p.GetParent()
            while owner and not owner.IsInstance():owner=owner.GetParent()
            assert owner and str(owner.GetPath()).endswith('/collisions')
            if str(owner.GetPath()) not in deinstanced:
                deinstanced.append(str(owner.GetPath()))
    for path in deinstanced:
        stage.GetPrimAtPath(path).SetInstanceable(False)
    supports=support_prims(MOBILE_MANIPULATOR_ROOT,stage)
    changed=[]
    for name,p in supports.items():
        assert not p.IsInstanceProxy(),f'Cannot author instance proxy: {p.GetPath()}'
        for parent in before['mesh_merge_parents']:
            if str(p.GetPath()) in {m['path'] for m in parent['members']}:
                col=PhysxSchema.PhysxMeshMergeCollisionAPI(stage.GetPrimAtPath(parent['path'])).GetCollisionMeshesCollectionAPI()
                col.GetExcludesRel().AddTarget(p.GetPath())
        UsdPhysics.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
        changed.append(str(p.GetPath()))
    after=audit(MOBILE_MANIPULATOR_ROOT,stage)
    for p in supports.values():
        assert p.HasAPI(UsdPhysics.CollisionAPI)
        assert all(str(p.GetPath()) not in {m['path'] for m in parent['members']} for parent in after['mesh_merge_parents'])
    stage.GetRootLayer().Save()
    (MOBILE_MANIPULATOR_ROOT/'generated/collision_schema_audit_v02_collisionfix.json').write_text(json.dumps(after,indent=2)+'\n')
    # Prove existing authored properties remain identical except collection excludes;
    # only new primitive API/enable attrs are introduced.
    exceptions={(parent['path'],'collection:collisionmeshes:excludes') for parent in before['mesh_merge_parents']}
    for old in Usd.PrimRange.Stage(source_stage,Usd.TraverseInstanceProxies()):
        new=stage.GetPrimAtPath(old.GetPath());assert new
        assert old.GetTypeName()==new.GetTypeName()
        for attr in old.GetAttributes():
            assert attr.Get()==new.GetAttribute(attr.GetName()).Get(),(old.GetPath(),attr.GetName())
        for rel in old.GetRelationships():
            if (str(old.GetPath()),rel.GetName()) not in exceptions:
                assert rel.GetTargets()==new.GetRelationship(rel.GetName()).GetTargets()
    # Formal gripper coupling is part of every freshly generated collisionfix asset.
    from tools.model.gripper_mimic_tools import configure_gripper_mimic
    gripper = configure_gripper_mimic(stage)
    stage.GetRootLayer().Save()
    return dict(output=str(output),deinstanced_collision_containers=deinstanced,changed_primitives=changed,no_duplicate_collection_membership=True,existing_attribute_values_unchanged_before_mimic_fix=True,gripper_mimic=gripper)
