"""RL-2：固定底盘三个实际观察视点与 RGB-D 感知；不抓取、不训练。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'mobile_manipulator/project_paths.py').is_file())
sys.path.insert(0, str(ROOT))
from isaaclab.app import AppLauncher
from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG
from mobile_manipulator.config.gripper_cfg import resolve_gripper_type
from mobile_manipulator.config.camera_cfg import get_wrist_camera_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-gpu', type=int, default=None)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(device=SIMULATION_CFG.device, rendering_mode=SIMULATION_CFG.rendering_mode)
    args = parser.parse_args()
    args.enable_cameras = True
    request = prepare_launch(args)
    out = args.out or ROOT/'generated/experiments/rl2_active_view'/datetime.now().strftime('%Y%m%d_%H%M%S')
    if not args._worker:
        out.mkdir(parents=True, exist_ok=False)
        # Kit 正式 fast shutdown 可能直接退出 Python，由外层检查真实退出码。
        cmd = [sys.executable, '-u', str(Path(__file__).resolve()), *sys.argv[1:],
               '--_worker', '--out', str(out)]
        print(f'[RL2] one Isaac worker; budget <=600 s; evidence={out}', flush=True)
        timed_out = False
        with (out/'run.log').open('w') as log:
            worker = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                code = worker.wait(timeout=570)
            except subprocess.TimeoutExpired:
                timed_out = True
                worker.terminate()
                try:
                    code = worker.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    code = worker.wait()
        path = out/'report.json'
        result = json.loads(path.read_text()) if path.exists() else {'status': 'FAIL', 'reason': 'no worker report'}
        result.update(exit_code=code, timed_out=timed_out, isaac_startups=1)
        if code != 0 or timed_out or not result.get('close_requested'):
            result['status'] = 'FAIL'
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
        print(f"[RL2] {result['status']}; exit={code}; report={path}", flush=True)
        raise SystemExit(0 if result['status'] == 'PASS' else 1)

    report = dict(status='FAIL', views=[], motions=[])
    app = runtime = None
    try:
        print('[RL2] AppLauncher BEFORE', flush=True)
        app = AppLauncher(args, multi_gpu=False).app
        print('[RL2] AppLauncher AFTER', flush=True)
        from mobile_manipulator.sim.runtime import SimulationRuntime, RuntimeOptions
        from mobile_manipulator.tasks.active_view.config import CONFIG
        from mobile_manipulator.tasks.active_view.experiment import run
        if resolve_gripper_type() != 'parallel':
            raise RuntimeError('RL-2 requires configured parallel; user selection is not overridden')
        runtime = SimulationRuntime(RuntimeOptions(device=args.device, gripper_type='parallel',
            scene=CONFIG.scene, enable_camera=True, render=not args.headless,
            camera_cfg=get_wrist_camera_config('real_intrinsics', enable_camera_preview=False)),
            launch_request=request)
        report['devices'] = runtime.device_report
        run(runtime, app, out, report)
    except BaseException as exc:
        report.update(status='FAIL', reason=repr(exc))
        traceback.print_exc()
    finally:
        try:
            if runtime is not None:
                runtime.close()
                report['runtime_closed'] = True
        except Exception as exc:
            report.update(status='FAIL', close_error=repr(exc))
            traceback.print_exc()
        report['close_requested'] = app is not None
        (out/'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
        print('[RL2] '+report['status']+'; application close requested', flush=True)
        if app is not None:
            app.close(wait_for_replicator=False)
    raise SystemExit(0 if report['status'] == 'PASS' else 1)


if __name__ == '__main__':
    main()
