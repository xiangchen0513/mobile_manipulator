"""独立、有界的 Isaac 启动/动态刚体诊断；不加载机器人或研究任务。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import subprocess
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mobile_manipulator.config.launch_device import prepare_launch, report_runtime_devices
from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--render-gpu', type=int, default=None)
parser.add_argument('--steps', type=int, default=120)
parser.add_argument('--run-dir', type=Path, default=None)
parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device=SIMULATION_CFG.device, rendering_mode=SIMULATION_CFG.rendering_mode)
args = parser.parse_args()
if args.steps < 60 or args.steps > 1200:
    parser.error('--steps must be in [60, 1200] (dt=0.01 s)')
try:
    requested = prepare_launch(args)
except ValueError as exc:
    parser.error(str(exc))
out = args.run_dir or ROOT/'generated/evidence/isaac_runtime'/datetime.now().strftime('%Y%m%d_%H%M%S')
out.mkdir(parents=True, exist_ok=True)
if not args._worker:
    if (out/'report.json').exists():
        parser.error('run-dir already contains report.json; choose a new directory to preserve evidence')
    # Kit fast shutdown 可直接结束 Python；用外层进程验证真实退出码，
    # 不禁用正式默认退出路径，不将 close() 返回/内部 PASS 当成进程成功。
    print('[RUNTIME] Worker BEFORE (one Isaac process)', flush=True)
    completed = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                               *sys.argv[1:], '--_worker', '--run-dir', str(out)])
    path = out/'report.json'
    result = json.loads(path.read_text()) if path.exists() else {'pass_test': False}
    result['worker_exit_code'] = completed.returncode
    result['application_closed'] = completed.returncode == 0 and result.get('close_requested', False)
    result['pass_test'] = bool(result.get('pass_test') and result['application_closed'])
    path.write_text(json.dumps(result, indent=2)+'\n')
    print('[RUNTIME] Application process EXIT '+str(completed.returncode), flush=True)
    print('[RUNTIME] FINAL '+('PASS' if result['pass_test'] else 'FAIL')+' '+str(out), flush=True)
    raise SystemExit(0 if result['pass_test'] else 1)
report = dict(pass_test=False, request=requested, steps=args.steps,
              scope='Standalone falling cube only; not robot/RGB-D/grasp acceptance')
app = sim = None
exit_code = 1
try:
    print('[RUNTIME] AppLauncher BEFORE', flush=True)
    launcher = AppLauncher(args, multi_gpu=False)
    app = launcher.app
    print('[RUNTIME] AppLauncher AFTER', flush=True)
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaacsim.core.api.objects import GroundPlane

    print('[RUNTIME] SimulationContext BEFORE', flush=True)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=.01, device=args.device))
    print('[RUNTIME] SimulationContext AFTER', flush=True)
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe()
        sim._app_control_on_stop_handle = None
    report['devices'] = report_runtime_devices(requested, sim)
    if requested['render_gpu'] is not None:
        assert report['devices']['renderer_active_gpu'] == requested['render_gpu']
    GroundPlane('/World/Ground', size=5., z_position=0.)
    light = sim_utils.DistantLightCfg(intensity=2500.)
    light.func('/World/Light', light)
    cube = RigidObject(RigidObjectCfg(prim_path='/World/Cube',
        spawn=sim_utils.CuboidCfg(size=(.1, .1, .1),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.8, .15, .1))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0., 0., 1.))))
    sim.set_camera_view([2., 2., 1.5], [0., 0., .4])
    print('[RUNTIME] Reset BEFORE', flush=True)
    sim.reset()
    print('[RUNTIME] Reset AFTER', flush=True)
    report['state_device'] = str(cube.data.root_state_w.device)
    assert torch.device(cube.device) == torch.device(sim.device)
    report['initial_z'] = float(cube.data.root_pos_w[0, 2])
    heights = []
    for i in range(args.steps):
        assert app.is_running() and sim.is_playing(), 'Application stopped before completion'
        cube.write_data_to_sim()
        sim.step()
        cube.update(.01)
        assert torch.isfinite(cube.data.root_state_w).all()
        heights.append(float(cube.data.root_pos_w[0, 2]))
        if i == 0:
            print('[RUNTIME] First physics step', flush=True)
    print('[RUNTIME] Continuous physics steps COMPLETE', flush=True)
    report.update(heights=heights, final_z=heights[-1])
    assert report['initial_z'] - min(heights) > .5, 'Cube did not fall'
    assert abs(heights[-1] - .05) < .02, 'Cube did not settle on ground'
    report['pass_test'] = True
    exit_code = 0
except Exception as exc:
    report.update(error=repr(exc), traceback=traceback.format_exc())
    traceback.print_exc()
finally:
    # 即使原生 shutdown 异常，也保留物理检查结果；最终退出仍须核对进程状态。
    report['application_closed'] = False
    report['close_requested'] = app is not None
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    try:
        if sim is not None:
            sim.clear_all_callbacks()
            sim_utils.SimulationContext.clear_instance()
        if app is not None:
            print('[RUNTIME] Application close BEFORE', flush=True)
            app.close(wait_for_replicator=False)
            print('[RUNTIME] Application close AFTER', flush=True)
            report['application_closed'] = True
    except Exception as exc:
        report.update(pass_test=False, close_error=repr(exc))
        exit_code = 1
        traceback.print_exc()
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print('[RUNTIME] WORKER RESULT '+('PASS' if exit_code == 0 else 'FAIL')+' '+str(out), flush=True)
raise SystemExit(exit_code)
