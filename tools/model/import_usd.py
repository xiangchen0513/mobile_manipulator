"""Isaac Sim 4.5 URDF importer; run with env_isaaclab Python."""
# Standalone execution: locate this component, independent of cwd/directory depth.
import sys
from pathlib import Path

if __package__ in (None, ""):
    MOBILE_MANIPULATOR_ROOT = next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "mobile_manipulator/project_paths.py").is_file()
    )
    sys.path.insert(0, str(MOBILE_MANIPULATOR_ROOT))
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

import argparse
import json

parser = argparse.ArgumentParser()
parser.add_argument('--overwrite', action='store_true')
parser.add_argument('--v02', action='store_true')
parser.add_argument('--merge-fixed', action='store_true')
parser.add_argument('--postprocess-only', action='store_true', help='Create collisionfix from existing merged USD, without reimport')
parser.add_argument('--finalize-gripper', action='store_true', help='Idempotently update only mimic engineering settings in existing collisionfix USD')
args = parser.parse_args()
if args.finalize_gripper and not args.postprocess_only:
    parser.error('--finalize-gripper requires --postprocess-only --v02 --merge-fixed')
if args.postprocess_only and not (args.v02 and args.merge_fixed):
    parser.error('--postprocess-only requires --v02 --merge-fixed')
if args.merge_fixed and not args.v02:
    parser.error('--merge-fixed requires --v02')
suffix = '_v02' if args.v02 else ''
output_suffix = suffix + ('_merged' if args.merge_fixed else '')
output = MOBILE_MANIPULATOR_ROOT / f'assets/mobile_manipulator{output_suffix}.usd'
if output.exists() and not args.overwrite and not args.postprocess_only:
    raise SystemExit(f'Already exists: {output}; use --overwrite to regenerate.')
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'multi_gpu': False})
try:
    if args.finalize_gripper:
        import hashlib
        from pxr import Usd
        from tools.model.gripper_mimic_tools import configure_gripper_mimic
        target=MOBILE_MANIPULATOR_ROOT/'assets/mobile_manipulator_v02_collisionfix.usd'
        out=MOBILE_MANIPULATOR_ROOT/'generated/beta3_finalization'
        out.mkdir(parents=True,exist_ok=True)
        original=target.read_bytes()
        backup=out/'before_collisionfix.usd'
        if not backup.exists(): backup.write_bytes(original)
        stage=Usd.Stage.Open(str(target))
        report=configure_gripper_mimic(stage)
        report['asset_sha256_before']=hashlib.sha256(original).hexdigest()
        stage.GetRootLayer().Save()
        report['asset_sha256_after']=hashlib.sha256(target.read_bytes()).hexdigest()
        (out/'formal_mimic_postprocess.json').write_text(json.dumps(report,indent=2)+'\n')
        print('FORMAL_MIMIC_FIX_PASS',report['changed_properties'],flush=True)
    elif args.postprocess_only:
        from pxr import Usd
        from tools.model.collision_schema_tools import postprocess_merged_primitive_colliders
        from tools.model.validate_merged_usd import validate
        evidence=json.loads((MOBILE_MANIPULATOR_ROOT/'generated/primitive_collision_diagnostic_v02.json').read_text())
        assert evidence['diagnosis_confirmed'], 'A/B evidence required before postprocessing'
        target=MOBILE_MANIPULATOR_ROOT/'assets/mobile_manipulator_v02_collisionfix.usd'
        report=postprocess_merged_primitive_colliders(MOBILE_MANIPULATOR_ROOT,output,target)
        report['structure']=validate(MOBILE_MANIPULATOR_ROOT,Usd.Stage.Open(str(target)),
            'collisionfix_structure_validation_v02.json','mobile_manipulator_v02_merged.usd')
        assert report['structure']['pass']
        (MOBILE_MANIPULATOR_ROOT/'generated/collisionfix_postprocess_v02.json').write_text(json.dumps(report,indent=2)+'\n')
        print('COLLISIONFIX_PASS',str(target),flush=True)
    else:
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension('isaacsim.asset.importer.urdf')
        import omni.kit.commands
        from pxr import Usd, UsdGeom, UsdPhysics
        ok, config = omni.kit.commands.execute('URDFCreateImportConfig')
        assert ok
        config.set_merge_fixed_joints(args.merge_fixed)
        config.set_fix_base(False)
        config.set_self_collision(False)
        config.set_import_inertia_tensor(True)
        config.set_collision_from_visuals(False)
        config.set_replace_cylinders_with_capsules(False)
        config.set_distance_scale(1.0)
        config.set_make_default_prim(True)
        config.set_create_physics_scene(False)
        ok, result = omni.kit.commands.execute(
            'URDFParseAndImportFile',
            urdf_path=str(MOBILE_MANIPULATOR_ROOT / f'generated/mobile_manipulator{suffix}_isaac.urdf'),
            import_config=config, dest_path=str(output))
        assert ok and output.is_file() and output.stat().st_size > 0, result
        stage = Usd.Stage.Open(str(output))
        assert stage and stage.GetDefaultPrim()
        prims = list(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
        report = dict(output=str(output), default_prim=str(stage.GetDefaultPrim().GetPath()),
                      meshes=sum(p.IsA(UsdGeom.Mesh) for p in prims),
                      joints=[str(p.GetPath()) for p in prims if p.IsA(UsdPhysics.Joint)],
                      rigid_bodies=[str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)])
        urdf_report = json.loads((MOBILE_MANIPULATOR_ROOT / f'generated/urdf_validation{suffix}.json').read_text())
        names = {p.GetName() for p in prims}
        report['missing_links'] = sorted(set(urdf_report['link_names']) - names)
        if not args.merge_fixed:
            assert not report['missing_links'], report['missing_links']
        assert report['meshes'] > 0
        report['merge_fixed_joints'] = args.merge_fixed
        report['mass_attributes'] = [dict(path=str(p.GetPath()), mass=UsdPhysics.MassAPI(p).GetMassAttr().Get(),
                                        authored=UsdPhysics.MassAPI(p).GetMassAttr().HasAuthoredValueOpinion())
                                     for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        report['drives'] = [dict(path=str(p.GetPath()), attributes={a.GetName(): str(a.Get()) for a in p.GetAttributes()
                                if a.GetName().startswith('drive:')}) for p in prims if p.IsA(UsdPhysics.Joint)]
        (MOBILE_MANIPULATOR_ROOT / f'generated/usd_validation{output_suffix}.json').write_text(json.dumps(report, indent=2) + '\n')
        if args.merge_fixed:
            from tools.model.validate_merged_usd import validate
            comparison = validate(MOBILE_MANIPULATOR_ROOT, stage)
            assert comparison['pass'], 'Merged structural validation failed; see merge_fixed_frame_validation_v02.json'
        print('USD_IMPORT_PASS', json.dumps(report), flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
    print('USD_IMPORT_FAILED', flush=True)
    app.close(wait_for_replicator=False)
    raise
else:
    app.close(wait_for_replicator=False)
