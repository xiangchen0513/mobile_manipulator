"""Automated safe arm motion and authoritative runtime joint-limit rejection."""
import json
import subprocess
import sys
from datetime import datetime


def run_check(demo, app, root):
    import numpy as np
    out = root / 'generated/evidence/arm_motion_safety' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    # Exact user-reported target; all six values are checked against live USD limits.
    observed_deg = [2., -99., -6.6, 2.5, 150.2, -5.3]
    observed_rad = np.deg2rad(observed_deg)
    limits = np.asarray(demo.runtime_server.limits)
    violations = [dict(joint=demo.robot.joint_names[demo.ids[i]], requested_rad=float(q),
        allowed_rad=limits[i].tolist()) for i,q in enumerate(observed_rad)
        if not limits[i][0] <= q <= limits[i][1]]
    report = dict(pass_test=False, runtime_limits_rad=limits.tolist(),
        user_reported_pose_deg=observed_deg, user_reported_pose_rad=observed_rad.tolist(),
        user_reported_pose_limit_violations=violations,
        user_reported_pose_classification='JOINT_LIMIT_VIOLATION' if violations else 'VALID_JOINTS_VISUAL_SELF_PENETRATION_REPORTED',
        stages=[])
    try:
        target = demo.arm_home[0].detach().cpu().numpy().copy(); target[0] += .05
        demo.arm_command.move(target.tolist(), 1/120)
        while demo.arm_command.state != 'HOLD':
            if not app.is_running(): raise RuntimeError('GUI closed during safe arm pose')
            demo.step()
        for _ in range(120): demo.step()
        safe_error = float(np.max(np.abs(demo.robot.data.joint_pos[0,demo.ids].cpu().numpy()-demo.arm_command.target)))
        invalid = target.copy(); invalid[2] = .35
        accepted_before = tuple(demo.arm_command.target)
        result = subprocess.run([sys.executable, str(root/'launch/control/send_arm_target.py'),
            '--rad', *map(str, invalid)], capture_output=True, text=True, timeout=10)
        if result.returncode == 0 or 'joint3' not in result.stdout+result.stderr:
            raise AssertionError(f'Out-of-limit target was not rejected: {result.stdout} {result.stderr}')
        unchanged = tuple(demo.arm_command.target) == accepted_before
        if not unchanged: raise AssertionError('Rejected target changed active target')
        report['stages'] += [dict(name='safe_pose', max_error_rad=safe_error),
            dict(name='joint_limit_rejection', requested_rad=invalid.tolist(), returncode=result.returncode,
                 active_target_unchanged=unchanged, response=(result.stdout+result.stderr).strip())]
        home = demo.arm_home[0].cpu().numpy().tolist(); demo.arm_command.move(home,1/120)
        while demo.arm_command.state != 'HOLD': demo.step()
        for _ in range(120): demo.step()
        home_error = float(np.max(np.abs(demo.robot.data.joint_pos[0,demo.ids].cpu().numpy()-home)))
        report['stages'].append(dict(name='return_home', max_error_rad=home_error))
        report['pass_test'] = safe_error < .05 and home_error < .03
    finally:
        (out/'report.json').write_text(json.dumps(report,indent=2))
        print('ARM_MOTION_SAFETY_RESULT', str(out), json.dumps(report), flush=True)


if __name__ == '__main__':
    from pathlib import Path
    import runpy
    root = next(p for p in Path(__file__).resolve().parents
                if (p/'mobile_manipulator/project_paths.py').is_file())
    import sys
    sys.path.insert(0, str(root))
    sys.argv = [str(root/'launch/mobile_manipulator_gui.py'), '--arm-safety-mission', *sys.argv[1:]]
    runpy.run_path(sys.argv[0], run_name='__main__')
