"""独立运行核心的有界 RGB-D 观察演示；不启用键盘/Socket，不执行未验证视点转移。"""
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
    out = args.out or ROOT/'generated/experiments/rl1_runtime'/datetime.now().strftime('%Y%m%d_%H%M%S')
    if not args._worker:
        out.mkdir(parents=True, exist_ok=False)
        # Kit 正式 fast shutdown 可能直接退出 Python，由外层检查真实退出码。
        cmd = [sys.executable, '-u', str(Path(__file__).resolve()), *sys.argv[1:],
               '--_worker', '--out', str(out)]
        print(f'[PREVIEW] one Isaac worker; budget <=600 s; evidence={out}', flush=True)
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
        print(f"[PREVIEW] {result['status']}; exit={code}; report={path}", flush=True)
        raise SystemExit(0 if result['status'] == 'PASS' else 1)

    report = dict(status='FAIL', scene='experiment1_table50', observation_motion='NOT RUN: path not verified')
    app = runtime = None
    try:
        print('[PREVIEW] AppLauncher BEFORE', flush=True)
        app = AppLauncher(args, multi_gpu=False).app
        print('[PREVIEW] AppLauncher AFTER', flush=True)
        # Isaac 类型只在 App 启动后导入；不 import GUI 入口。
        import numpy as np
        from PIL import Image
        from mobile_manipulator.sim.runtime import SimulationRuntime, RuntimeOptions
        from mobile_manipulator.control.contact_safety import OperationCancelledError

        gripper_type = resolve_gripper_type()
        if gripper_type != 'parallel':
            raise RuntimeError('This preview expects configured parallel; not overriding user configuration')
        runtime = SimulationRuntime(RuntimeOptions(
            device=args.device, gripper_type=gripper_type, scene='experiment1_table50',
            enable_camera=True, camera_cfg=get_wrist_camera_config('real_intrinsics', enable_camera_preview=False),
            render=not args.headless), launch_request=request)
        report['devices'] = runtime.device_report

        def step():
            if not app.is_running() or runtime.step() is None:
                raise RuntimeError('application/timeline stopped')

        def settle():
            for _ in range(300):
                if runtime.ready:
                    return
                step()
            raise TimeoutError('settling did not finish')

        def capture(label, after_key=None):
            for _ in range(100):
                frame = runtime.read_rgbd(after_key=after_key)
                if frame is not None and frame.valid_depth.any():
                    break
                step()
            else:
                raise TimeoutError('no fresh valid RGB-D frame')
            assert frame.rgb.dtype == np.uint8 and frame.depth_m.dtype == np.float32
            assert frame.rgb.shape[:2] == frame.depth_m.shape == frame.valid_depth.shape
            assert np.isfinite(frame.K).all() and np.isfinite(frame.T_world_optical).all()
            Image.fromarray(frame.rgb).save(out/f'{label}_rgb.png')
            np.save(out/f'{label}_depth_m.npy', frame.depth_m)
            # 仅用于查看；原始度量深度单独保存，不以归一化图作测量。
            gray = np.zeros(frame.depth_m.shape, dtype=np.uint8)
            gray[frame.valid_depth] = (np.clip(frame.depth_m[frame.valid_depth]/2., 0, 1)*255).astype(np.uint8)
            Image.fromarray(gray).save(out/f'{label}_depth_preview.png')
            metadata = dict(key=frame.key, timestamp_sim_s=frame.timestamp_sim_s,
                K=frame.K.tolist(), T_world_optical=frame.T_world_optical.tolist(),
                robot_q_at_capture=frame.robot_q_at_capture.tolist(), valid_depth_count=int(frame.valid_depth.sum()),
                state=runtime.robot_state())
            (out/f'{label}.json').write_text(json.dumps(metadata, indent=2)+'\n')
            return frame, metadata

        settle()
        before, report['initial'] = capture('initial')
        limits = runtime.control_limits()
        assert limits['arm_joint_names'] == [f'xarm_joint{i}' for i in range(1,7)]
        # 仅重申已稳定的原目标，验证命令链；不新增空间运动或重验夹爪三开度。
        base_id = runtime.submit_base_velocity([0., 0., 0.])
        arm_id = runtime.submit_arm_target(runtime.arm_command.command, tolerance_rad=.01, timeout_s=2.)
        grip_id = runtime.submit_gripper_target(runtime.gripper.opening)
        for _ in range(150):
            step()
            if runtime.command_result(arm_id)['status'] == 'succeeded':
                break
        report['hold_command'] = runtime.command_result(arm_id)
        assert report['hold_command']['status'] == 'succeeded'
        _, report['after_hold'] = capture('after_hold', after_key=before.key)
        runtime.cancel_commands('preview_cancel')
        assert runtime.command_result(base_id)['status'] == 'cancelled'
        assert runtime.command_result(grip_id)['status'] == 'cancelled'
        old_ticket = runtime.safety_ticket()
        pending_id = runtime.submit_arm_target(runtime.arm_command.command)
        runtime.reset()
        assert runtime.read_rgbd() is None
        assert runtime.command_result(pending_id)['status'] == 'cancelled'
        try:
            runtime.submit_arm_target(runtime.arm_command.command, ticket=old_ticket)
        except OperationCancelledError:
            report['old_ticket_rejected'] = True
        else:
            raise AssertionError('old reset generation accepted')
        settle()
        reset_frame, report['after_reset'] = capture('after_reset', after_key=before.key)
        assert reset_frame.reset_generation > before.reset_generation
        assert reset_frame.camera_epoch > before.camera_epoch
        report.update(status='PASS', reset_count=runtime.reset_count,
                      steps=runtime.steps, no_keyboard_or_socket=True)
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
        print('[PREVIEW] '+report['status']+'; application close requested', flush=True)
        if app is not None:
            app.close(wait_for_replicator=False)
    raise SystemExit(0 if report['status'] == 'PASS' else 1)


if __name__ == '__main__':
    main()
