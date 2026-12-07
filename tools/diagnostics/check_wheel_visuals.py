"""B1 小范围运行验收：实际速度、轮子 Visual、支撑隔离和 Reset。"""
from datetime import datetime
from pathlib import Path
import argparse
import json
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--reset-only', action='store_true', help='仅补测 Reset 与支撑审计，保留其他阶段已有证据')
opts, remaining = parser.parse_known_args()
out = ROOT/'generated/evidence/wheel_visuals'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out.mkdir(parents=True)
sys.argv = [str(ROOT/'launch/mobile_manipulator_gui.py'), '--scene', 'empty',
            '--base-safety-mode', 'task', *remaining]
ns = runpy.run_path(sys.argv[0], run_name='wheel_visual_check')
app = ns['app']
demo = None
report = dict(pass_test=False, phases={}, scope='B1 visuals only; not full Beta2', reset_only=opts.reset_only)
trace = []
started = time.monotonic()
try:
    import numpy as np
    from scipy.spatial.transform import Rotation
    from pxr import UsdGeom
    from mobile_manipulator.tasks.safety import task_step
    from mobile_manipulator.scene.planar_support import audit_planar_support
    demo = ns['Demo']()
    visual = demo.wheel_visuals
    report.update(device=demo.sim.device, joint_names=demo.robot.joint_names,
                  body_names=demo.robot.body_names, radii_m=visual.radii.tolist(),
                  center_local_m=visual.center_local.tolist(), positions_xy_m=visual.positions_xy.tolist())
    assert demo.robot.num_joints == 8  # 平行夹爪正式基线，不能增加轮轴 DOF。
    stage = demo.sim.stage
    root = stage.GetPrimAtPath('/World/Robot/base_footprint')

    def support_signature():
        cache = UsdGeom.XformCache()
        inverse = cache.GetLocalToWorldTransform(root).GetInverse()
        return {name: dict(matrix=np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))*inverse),
                          attrs={a.GetName(): str(a.Get()) for a in stage.GetPrimAtPath(path).GetAttributes()},
                          relationships={r.GetName(): str(r.GetTargets()) for r in stage.GetPrimAtPath(path).GetRelationships()})
                for name, path in demo.wheels.items()}

    support_before = support_signature()

    def step(label, count):
        rows = []
        for _ in range(count):
            if time.monotonic()-started > 135:
                raise TimeoutError('B1 bounded check exceeded 135 seconds after App startup')
            assert app.is_running() and demo.sim.is_playing()
            previous = visual.angles.copy()
            task_step(demo)
            state = demo.robot.data.root_state_w[0].cpu().numpy()
            w, x, y, z = state[3:7]
            yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
            c, s = np.cos(yaw), np.sin(yaw)
            body_com = np.array([c*state[7]+s*state[8], -s*state[7]+c*state[8], state[12]])
            increment = (visual.angles-previous+np.pi) % (2*np.pi)-np.pi
            np.testing.assert_allclose(increment, visual.rates*ns['DT'], atol=1e-10)
            for angle, op, initial in zip(visual.angles, visual.ops, visual.initial):
                actual = np.array(op.Get()*initial.GetInverse())[:3, :3].T
                expected = Rotation.from_rotvec([0, angle, 0]).as_matrix()
                np.testing.assert_allclose(actual, expected, atol=1e-8)
            row = dict(phase=label, body_com_velocity=body_com.tolist(),
                       wheel_center_velocity=visual.velocity.tolist(), rates=visual.rates.tolist(),
                       angles=visual.angles.tolist(), supported=demo.snapshot()['wheels'])
            rows.append(row)
            trace.append(row)
        return rows

    def capture(label):
        from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
        state = demo.robot.data.root_state_w[0].cpu().numpy()
        rotation = Rotation.from_quat(state[[4,5,6,3]])
        demo.sim.set_camera_view(state[:3]+rotation.apply([.5,.7,.3]),
                                 state[:3]+rotation.apply([.186,.239,.075564]))
        for _ in range(8): demo.sim.render()
        capture_viewport_to_file(get_active_viewport(), str(out/(label+'.png')))
        for _ in range(8): demo.sim.render()

    step('settle', 240)
    capture('initial')
    # 方向预期独立列出；正号均表示绕轮子局部 +Y，不使用电机接线极性。
    cases = [('stationary',[0,0,0],[0,0,0,0]), ('forward',[.1,0,0],[1,1,1,1]),
             ('backward',[-.1,0,0],[-1,-1,-1,-1]), ('left',[0,.1,0],[-1,1,1,-1]),
             ('right',[0,-.1,0],[1,-1,-1,1]), ('ccw',[0,0,.2],[-1,1,-1,1]),
             ('cw',[0,0,-.2],[1,-1,1,-1]), ('combined',[.1,.06,.2],[-1,1,1,1]),
             ('stop',[0,0,0],[0,0,0,0])]
    if opts.reset_only:
        cases = [('reset_prepare', [.1,0,0], [1,1,1,1])]
    for label, command, signs in cases:
        demo.keyboard.clear()
        demo.keyboard.enabled = True
        demo.external_base_command = command
        demo.external_base_until = time.monotonic()+120
        rows = step(label, 96)
        steady = rows[-48:]
        mean = np.mean([r['body_com_velocity'] for r in steady], axis=0)
        error = np.abs(mean-command)
        # 复用 Beta2 既有平面速度阈值，不放宽；本诊断不替代完整 Beta2。
        assert np.all(error < [.005,.005,.008]), (label, error)
        rates = np.mean([r['rates'] for r in steady], axis=0)
        np.testing.assert_array_equal(np.sign(rates), signs)
        assert all(all(r['supported']) for r in steady), label
        if label in ('stationary','stop'):
            np.testing.assert_allclose([r['angles'] for r in steady],
                np.tile(steady[0]['angles'], (len(steady),1)), atol=1e-12)
        if label == 'combined':
            assert np.min(np.diff(np.sort(rates))) > .01
        after = support_signature()
        for name, before in support_before.items():
            np.testing.assert_allclose(after[name]['matrix'], before['matrix'], atol=1e-7)
            assert after[name]['attrs'] == before['attrs']
            assert after[name]['relationships'] == before['relationships']
        report['phases'][label] = dict(pass_test=True, command=command, mean_actual_body_com=mean.tolist(),
            mean_visual_rates=rates.tolist(), velocity_error=error.tolist(),
            final_angles=visual.angles.tolist(), support_colliders_unchanged=True)
        if label in ('forward','combined'): capture(label)
    demo.reset()
    np.testing.assert_array_equal(visual.angles, np.zeros(4))
    for op, initial in zip(visual.ops, visual.initial):
        assert op.Get() == initial
    reset_rows = step('reset_settle', 120)
    # Reset 当刻精确归零；后续真实沉降仍须按实际速度积分（step 已逐帧核对）。
    # 稳定后才要求角度不再变化，不能把沉降累计转角当成 Reset 残留。
    steady = reset_rows[-30:]
    np.testing.assert_array_equal([r['rates'] for r in steady], np.zeros((30,4)))
    np.testing.assert_allclose([r['angles'] for r in steady],
        np.tile(steady[0]['angles'], (30,1)), atol=1e-12)
    report['phases']['reset'] = dict(pass_test=True, exact_zero_at_reset=True,
        angles_after_settle=visual.angles.tolist(), stationary_tail_steps=30)
    capture('reset')
    report['support_audit'] = audit_planar_support(stage, demo.wheels)
    report['pass_test'] = True
except Exception as exc:
    import traceback
    report['error'] = repr(exc)
    traceback.print_exc()
finally:
    report['wall_s_after_app'] = time.monotonic()-started
    (out/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str)+'\n')
    (out/'trace.json').write_text(json.dumps(trace)+'\n')
    print('WHEEL_VISUAL_RESULT', report['pass_test'], out, flush=True)
    if demo is not None: demo.close()
    sim = ns['sim_utils'].SimulationContext.instance()
    if sim is not None:
        sim.clear_all_callbacks()
        ns['sim_utils'].SimulationContext.clear_instance()
    app.close(wait_for_replicator=False)
