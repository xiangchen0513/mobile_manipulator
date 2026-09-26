"""Finalize all beta2 results, including failed/not-run tests and complete logs."""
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

from collections import Counter, defaultdict
import json
import re
import numpy as np



def scan_log(path):
    lines = path.read_text(errors='replace').splitlines()
    # Kit and Python output can interleave. Require a real Kit severity prefix,
    # then cut our own JSON records so quoted errors are not counted a second time.
    messages = []
    for line in lines:
        m = re.match(r'^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[[\d,]+ms\] \[(Error|Fatal|Warning)\] \[([^]]+)\] (.*)', line)
        if m:
            severity, source, text = m.groups()
            text = text.split('BETA2_', 1)[0]
            messages.append((severity, source, text))
    errors = [dict(severity=s, source=p, text=t) for s, p, t in messages if s in ('Error', 'Fatal')]
    physx = [e for e in errors if any(w in (e['source']+' '+e['text']).lower()
                                     for w in ('physx', 'physics', 'articulation', 'solver', 'invalid transform'))]
    warnings = Counter()
    for severity, source, text in messages:
        if severity == 'Warning' and source == 'omni.physx.plugin':
            key = 'PxShape material/face-index warning (includes lines truncated by console interleaving)' if 'PxShape' in text else text
            warnings[key] += 1
    return dict(physx_errors=physx, other_errors=[e for e in errors if e not in physx], physx_warnings=dict(warnings),
                invalid_physics_messages=[dict(source=p, text=t) for _, p, t in messages
                                          if any(w in t.lower() for w in ('invalid transform', 'contact solver error', 'articulation error'))])


def summarize_formal(out):
    from tests.run_beta2_regression import TRIALS, protected_hashes
    from dataclasses import asdict
    from mobile_manipulator.config import BASE_COMMAND_LIMITS, CONFIGURATION_SOURCE
    from mobile_manipulator.config import ARM_CONTROL_CFG, ARM_CONFIGURATION_SOURCE
    manifest = json.loads((out/'run_manifest.json').read_text())
    baseline = manifest['protected_hashes_before']
    unchanged = protected_hashes() == baseline == manifest.get('protected_hashes_after')
    rows = {}; phases = {}; audits = {}; logs = {}; gates = {}
    maximum = dict(roll_deg=0., pitch_deg=0., z_deviation_m=0., motion_z_deviation_m=0., arm_deviation_deg=0.)
    for trial in TRIALS:
        entry = manifest['trials'].get(trial)
        if not entry:
            rows[trial] = dict(status='NOT_RUN'); gates[trial] = False; continue
        logs[trial] = scan_log(Path(entry['log']))
        log_ok = not (logs[trial]['physx_errors'] or logs[trial]['invalid_physics_messages'])
        result_path = out/f'{trial}_result.json'
        if not result_path.exists():
            rows[trial] = dict(status='FAIL', reason='Missing trial result'); gates[trial] = False; continue
        result = json.loads(result_path.read_text())
        audits[trial] = result['contact_audit']
        trial_ok = (entry['exit_code'] == 0 and result['pass_test'] and log_ok
                    and result['protected_hashes'] == baseline and audits[trial].get('pass_test', False))
        for name in result['phases']:
            r = json.loads((out/f'beta2_{name}.json').read_text())
            with np.load(out/f'beta2_{name}_trajectory.npz') as d:
                preserved = np.array_equal(d['before_root_velocity'][:,2:5], d['written_root_velocity'][:,2:5])
                yaw = d['rpy_rad'][:-1,2]; cmd = d['clamped_body']
                expected = np.column_stack((np.cos(yaw)*cmd[:,0]-np.sin(yaw)*cmd[:,1],
                                            np.sin(yaw)*cmd[:,0]+np.cos(yaw)*cmd[:,1], cmd[:,2]))
                transform_error = float(np.abs(d['target_world']-expected).max())
                finite = all(np.isfinite(d[k]).all() for k in d.files)
                # Reconstruct pairwise contact events independently of runtime telemetry.
                by_step = defaultdict(list)
                for event in r['contact_events']: by_step[event['step']].append(event)
                audit = json.loads((out/f'{trial}_runtime_audit.json').read_text())
                pairs = set(); reconstructed = []
                for step in range(r['global_start_step']+1, r['global_start_step']+r['steps']+1):
                    for event in by_step[step]:
                        for wheel, collider in audit['support_paths'].items():
                            if collider not in event['paths']: continue
                            ground = next(p for p in event['paths'] if '/Ground/' in p)
                            if 'LOST' in event['type']: pairs.discard((wheel, ground))
                            elif event['points'] > 0: pairs.add((wheel, ground))
                    reconstructed.append([any(w == wheel for w, _ in pairs) for wheel in r['wheel_names']])
                contact_match = np.array_equal(reconstructed, d['wheel_contact'])
            r.update(preservation_exact=bool(preserved), transform_audit_max_error=transform_error,
                     pairwise_contact_reconstruction_matches_npz=bool(contact_match), full_log_review_complete=True)
            r['pass'] = bool(r['pass'] and preserved and finite and contact_match and transform_error < 1e-6 and log_ok and unchanged)
            phases[name] = r['pass']; trial_ok &= r['pass']
            r.pop('contact_events')
            r.pop('log', None)
            if name == trial: rows[trial] = dict(status='PASS' if r['pass'] else 'FAIL', **r)
            maximum['roll_deg'] = max(maximum['roll_deg'], r['max_abs_roll_deg'])
            maximum['pitch_deg'] = max(maximum['pitch_deg'], r['max_abs_pitch_deg'])
            maximum['z_deviation_m'] = max(maximum['z_deviation_m'], r['max_root_z_deviation_m'])
            maximum['arm_deviation_deg'] = max(maximum['arm_deviation_deg'], max(r['arm_max_deviation_deg']))
            if not name.endswith('_settle') and name != 'zero':
                maximum['motion_z_deviation_m'] = max(maximum['motion_z_deviation_m'], r['max_root_z_deviation_m'])
        clamp = json.loads((out/f'{trial}_clamp.json').read_text())
        trial_ok &= (clamp['pass_test'] and clamp['command_limits'] == asdict(BASE_COMMAND_LIMITS)
                     and clamp['default_config']['pass_test'] and clamp['override_config']['pass_test'])
        if trial == 'clamp': rows[trial] = dict(status='PASS' if trial_ok else 'FAIL', **clamp)
        gates[trial] = bool(trial_ok)
        rows.setdefault(trial, dict(reason=result.get('failure') or 'Measured phase missing'))
        rows[trial]['status'] = 'PASS' if trial_ok else 'FAIL'
    result = dict(pass_test=bool(manifest['complete'] and unchanged and all(gates.values())),
                  command_limits=asdict(BASE_COMMAND_LIMITS), configuration_source=CONFIGURATION_SOURCE,
                  arm_control_config=asdict(ARM_CONTROL_CFG), arm_configuration_source=ARM_CONFIGURATION_SOURCE,
                  arm_initial_joint_pos_rad=list(ARM_CONTROL_CFG.initial_joint_pos),
                  change_kind='nonzero configured home; explicit runtime initialization; no actuator retuning',
                  tests=rows, phases=phases, trial_gates=gates, maxima=maximum, logs=logs,
                  contact_audits=audits, protected_assets_and_beta1_unchanged=unchanged,
                  protected_hashes_before=baseline, protected_hashes_after=protected_hashes(),
                  full_log_review_pending=False, independent_simulation_initialization=True,
                  model='Nominal holonomic planar base model; body-frame [vx,vy,wz] [m/s,m/s,rad/s]',
                  body_frame_90_setup='Command +0.4 rad/s yaw to approximately 90deg, stop, then body +x; no yaw pose reset',
                  history=dict(first_beta2='FAIL: pure yaw', contact_diagnostic='fixed-cylinder tangential friction is primary cause',
                               previous_acceptance=str(out/'previous_acceptance.json')))
    (MOBILE_MANIPULATOR_ROOT/'generated/beta2_acceptance.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print('BETA2_FINAL', result['pass_test'], 'maxima', maximum)
    for name, row in rows.items(): print(name, row['status'], row.get('mean_actual_body_planar_velocity'), row.get('yaw_change_rad'))
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=MOBILE_MANIPULATOR_ROOT/'generated/engineering_hygiene/beta2')
    summarize_formal(parser.parse_args().output_dir)
