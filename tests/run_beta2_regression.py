"""Run formal beta2 trials serially, each in a fresh simulator process."""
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
import hashlib
import json
import subprocess
from tools.diagnostics.audit_beta1_sources import asset_hashes

TRIALS = ('zero', 'x_positive', 'x_negative', 'y_positive', 'y_negative',
          'yaw_positive', 'yaw_negative', 'body_forward_90', 'combined', 'clamp')


def protected_hashes():
    hashes = asset_hashes()
    for name in ('mobile_manipulator/assets/mobile_manipulator_cfg.py',
                 'mobile_manipulator/control/planar_base.py', 'tests/test_arm_position_control.py',
                 'mobile_manipulator/config/base_control_cfg.py', 'mobile_manipulator/config/__init__.py',
                 'mobile_manipulator/config/arm_control_cfg.py',
                 'mobile_manipulator/control/arm_state.py', 'mobile_manipulator/control/__init__.py',
                 'mobile_manipulator/scene/planar_support.py', 'generated/beta1_acceptance.json'):
        hashes[name] = hashlib.sha256((MOBILE_MANIPULATOR_ROOT/name).read_bytes()).hexdigest()
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=MOBILE_MANIPULATOR_ROOT/'generated/engineering_hygiene/beta2')
    args = parser.parse_args()
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    acceptance = MOBILE_MANIPULATOR_ROOT/'generated/beta2_acceptance.json'
    previous = json.loads(acceptance.read_text()) if acceptance.exists() else None
    history = out/'previous_acceptance.json'
    if previous and not history.exists():
        history.write_text(json.dumps(previous, indent=2)+'\n')
    acceptance.write_text(json.dumps(dict(pass_test=False, status='RUNNING', output_dir=str(out)), indent=2)+'\n')
    baseline_path = out/'frozen_hashes_before.json'
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else protected_hashes()
    assert protected_hashes() == baseline, 'Frozen files differ from pre-edit baseline'
    baseline_path.write_text(json.dumps(baseline, indent=2)+'\n')
    manifest = dict(trials={}, protected_hashes_before=baseline, complete=False)
    for trial in TRIALS:
        log = out/f'{trial}.log'
        # An initialization crash must never reuse a prior successful result.
        (out/f'{trial}_result.json').unlink(missing_ok=True)
        print('START', trial, flush=True)
        try:
            with log.open('w') as stream:
                process = subprocess.run([sys.executable, str(MOBILE_MANIPULATOR_ROOT/'tests/test_planar_base_control.py'),
                    '--trial', trial, '--headless', '--output-dir', str(out), '--console-log', str(log)],
                    cwd=MOBILE_MANIPULATOR_ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=300)
            code = process.returncode
        except subprocess.TimeoutExpired:
            code = 124
        manifest['trials'][trial] = dict(exit_code=code, log=str(log))
        (out/'run_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        print('FINISH', trial, 'exit', code, flush=True)
        if code:
            break
    manifest['protected_hashes_after'] = protected_hashes()
    manifest['complete'] = set(manifest['trials']) == set(TRIALS)
    (out/'run_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    from tests.summarize_beta2 import summarize_formal
    result = summarize_formal(out)
    return 0 if result['pass_test'] else 1


if __name__ == '__main__':
    sys.exit(main())
