"""Isaac Sim 4.5 URDF importer; run with env_isaaclab Python."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--overwrite', action='store_true')
args = parser.parse_args()
project = Path(__file__).resolve().parents[1]
output = project / 'assets/mobile_manipulator.usd'
if output.exists() and not args.overwrite:
    raise SystemExit(f'Already exists: {output}; use --overwrite to regenerate.')
from isaacsim import SimulationApp
app = SimulationApp({'headless': True})
try:
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension('isaacsim.asset.importer.urdf')
    import omni.kit.commands
    from pxr import Usd, UsdGeom, UsdPhysics
    ok, config = omni.kit.commands.execute('URDFCreateImportConfig')
    assert ok
    config.set_merge_fixed_joints(False)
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
        urdf_path=str(project / 'generated/mobile_manipulator_isaac.urdf'),
        import_config=config, dest_path=str(output))
    assert ok and output.is_file() and output.stat().st_size > 0, result
    stage = Usd.Stage.Open(str(output))
    assert stage and stage.GetDefaultPrim()
    prims = list(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
    report = dict(output=str(output), default_prim=str(stage.GetDefaultPrim().GetPath()),
                  meshes=sum(p.IsA(UsdGeom.Mesh) for p in prims),
                  joints=[str(p.GetPath()) for p in prims if p.IsA(UsdPhysics.Joint)],
                  rigid_bodies=[str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)])
    urdf_report = json.loads((project / 'generated/urdf_validation.json').read_text())
    names = {p.GetName() for p in prims}
    report['missing_links'] = sorted(set(urdf_report['link_names']) - names)
    assert not report['missing_links'], report['missing_links']
    assert report['meshes'] > 0
    (project / 'generated/usd_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print('USD_IMPORT_PASS', json.dumps(report), flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
    print('USD_IMPORT_FAILED', flush=True)
    app.close(wait_for_replicator=False)
    raise
else:
    app.close(wait_for_replicator=False)
