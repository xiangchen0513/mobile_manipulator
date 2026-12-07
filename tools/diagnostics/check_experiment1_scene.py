"""复用 GUI Demo 的有界新场景加载/几何检查；不执行遥控、Mission 或抓取。"""
from datetime import datetime
import json
from pathlib import Path
import runpy
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
out = ROOT / 'generated/evidence/experiment1_table50' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out.mkdir(parents=True, exist_ok=True)
sys.argv = [str(ROOT / 'launch/mobile_manipulator_gui.py'), '--scene', 'experiment1_table50',
            *sys.argv[1:]]
namespace = runpy.run_path(sys.argv[0], run_name='experiment1_geometry_check')
app = namespace['app']
demo = None
report = dict(pass_test=False, scene='experiment1_table50', motion_commands=False)
started = time.monotonic()
try:
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics

    demo = namespace['Demo']()
    cfg = demo.scene.cfg
    report['device'] = demo.sim.device
    stage = demo.sim.stage
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])

    def bounds(path):
        prim = stage.GetPrimAtPath(path)
        assert prim.IsValid(), path
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        return np.asarray(box.GetMin()), np.asarray(box.GetMax())

    def check_box(path, expected_lo, expected_hi):
        lo, hi = bounds(path)
        assert np.allclose(lo, expected_lo, atol=1e-6, rtol=0), (path, lo, expected_lo)
        assert np.allclose(hi, expected_hi, atol=1e-6, rtol=0), (path, hi, expected_hi)
        colliders = [p for p in Usd.PrimRange(stage.GetPrimAtPath(path))
                     if p.HasAPI(UsdPhysics.CollisionAPI)
                     and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
        assert len(colliders) == 1, path
        collision_lo, collision_hi = bounds(str(colliders[0].GetPath()))
        assert np.allclose(collision_lo, lo, atol=1e-6, rtol=0), path
        assert np.allclose(collision_hi, hi, atol=1e-6, rtol=0), path
        return dict(min=lo.tolist(), max=hi.tolist(),
                    collider=str(colliders[0].GetPath()), visual_collision_bounds_match=True)

    report['tabletop'] = check_box(cfg.table_path + '/Top', [.90, -.80, .48], [1.50, .80, .50])
    report['legs'] = []
    for i, x in enumerate((.96, 1.44)):
        for j, y in enumerate((-.74, .74)):
            report['legs'].append(check_box(f'{cfg.table_path}/Leg_{i}_{j}',
                [x-.02, y-.02, 0.], [x+.02, y+.02, .48]))
    center = np.asarray(cfg.occluder.spawn_position)
    half = np.asarray(cfg.occluder.size) / 2
    report['occluder'] = check_box(cfg.occluder.path, center-half, center+half)
    assert abs(report['occluder']['min'][2] - (.50 + cfg.occluder.initial_clearance)) < 1e-6
    center = np.asarray(cfg.target_position)
    half = np.asarray(cfg.target_size) / 2
    report['target_initial'] = check_box(cfg.target_path, center-half, center+half)
    assert abs(report['target_initial']['min'][2] - (.50 + cfg.target_clearance)) < 1e-6

    positions = []
    for _ in range(120):
        if time.monotonic() - started > 60:
            raise TimeoutError('scene geometry check exceeded 60 seconds after App startup')
        assert app.is_running() and demo.sim.is_playing()
        demo.step()
        positions.append(demo.scene.target.data.root_pos_w[0].cpu().numpy().copy())
    settled = np.asarray(positions[-30:])
    assert np.isfinite(settled).all()
    assert np.allclose(settled[-1, :2], cfg.target_position[:2], atol=1e-5, rtol=0)
    assert abs(settled[-1, 2] - cfg.target_size[2]/2 - .50) < .002
    assert float(np.ptp(settled, axis=0).max()) < .001
    report['target_settled'] = dict(center=settled[-1].tolist(),
        bottom_z=float(settled[-1, 2] - cfg.target_size[2]/2),
        last_30_steps_position_range_m=float(np.ptp(settled, axis=0).max()))
    report['roles'] = list(cfg.entity_roles)
    report['safety_state'] = demo.contact_safety.state
    assert report['safety_state'] == 'NORMAL'
    report['pass_test'] = True
except Exception as exc:
    report['error'] = repr(exc)
    raise
finally:
    report['wall_s_after_app_startup'] = time.monotonic() - started
    (out / 'geometry.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print('EXPERIMENT1_GEOMETRY_RESULT', report['pass_test'], out, flush=True)
    if demo is not None:
        demo.close()
    sim_utils = namespace['sim_utils']
    sim = sim_utils.SimulationContext.instance()
    if sim is not None:
        sim.clear_all_callbacks()
        sim_utils.SimulationContext.clear_instance()
    app.close(wait_for_replicator=False)
