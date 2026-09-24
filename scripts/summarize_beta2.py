"""Finalize all beta2 results, including failed/not-run tests and complete logs."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from audit_beta1_sources import asset_hashes

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT/'generated'
TESTS = ('zero', 'x_positive', 'x_negative', 'y_positive', 'y_negative',
         'yaw_positive', 'yaw_negative', 'body_forward_90', 'combined')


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


def main():
    acceptance = json.loads((OUT/'beta2_acceptance.json').read_text())
    audit = json.loads((OUT/'beta2_runtime_audit.json').read_text())
    log_paths = set()
    for name in acceptance['phases']:
        phase = json.loads((OUT/f'beta2_{name}.json').read_text())
        path = Path(phase.get('console_log_file', 'generated/beta2_base_control.log'))
        log_paths.add(path if path.is_absolute() else PROJECT/path)
    logs = {str(p.relative_to(PROJECT)): scan_log(p) for p in sorted(log_paths)}
    log_ok = not any(r['physx_errors'] or r['invalid_physics_messages'] for r in logs.values())
    current = asset_hashes()
    for name in ('mobile_manipulator/assets/mobile_manipulator_cfg.py', 'scripts/test_arm_position_control.py'):
        current[name] = hashlib.sha256((PROJECT/name).read_bytes()).hexdigest()
    unchanged = current == audit['protected_hashes']
    rows = {}
    maximum = dict(roll_deg=0., pitch_deg=0., z_deviation_m=0., motion_z_deviation_m=0., arm_deviation_deg=0.)
    for name in TESTS:
        if name not in acceptance['phases']:
            rows[name] = dict(status='NOT_RUN')
            continue
        path = OUT/f'beta2_{name}.json'
        r = json.loads(path.read_text())
        d = np.load(OUT/f'beta2_{name}_trajectory.npz')
        # Reconcile contact state by (wheel, ground shape), not just wheel name.
        by_step = defaultdict(list)
        for e in r['contact_events']:
            by_step[e['step']].append(e)
        end_step = max(by_step)
        start_step = r.get('global_start_step', end_step-r['steps'])+1
        pairs = set(); reconstructed = []
        for step in range(start_step, start_step+r['steps']):
            for e in by_step[step]:
                for wheel, collider in audit['support_paths'].items():
                    if collider not in e['paths']:
                        continue
                    ground = next(p for p in e['paths'] if '/Ground' in p)
                    if 'LOST' in e['type']:
                        pairs.discard((wheel, ground))
                    elif e['points'] > 0:
                        pairs.add((wheel, ground))
            reconstructed.append([any(w == wheel for w, _ in pairs) for wheel in r['wheel_names']])
        r['pairwise_contact_reconstruction_matches_npz'] = bool(np.array_equal(reconstructed, d['wheel_contact']))
        assert r['pairwise_contact_reconstruction_matches_npz'], 'Contact telemetry must be reconciled before reporting'
        r['ground_shape_event_counts'] = dict(Counter(p for e in r['contact_events'] for p in e['paths'] if '/Ground' in p))
        before = d['before_root_velocity']; written = d['written_root_velocity']
        preserved = bool(np.array_equal(before[:, 2:5], written[:, 2:5]))
        # Independent reference calculation audits official quaternion utility use.
        yaw = d['rpy_rad'][:-1, 2]; cmd = d['clamped_body']
        expected = np.column_stack((np.cos(yaw)*cmd[:, 0]-np.sin(yaw)*cmd[:, 1],
                                    np.sin(yaw)*cmd[:, 0]+np.cos(yaw)*cmd[:, 1], cmd[:, 2]))
        transform_error = float(np.abs(d['target_world']-expected).max())
        r['transform_audit_max_error'] = transform_error
        r['full_log_review_complete'] = True
        r['preservation_exact'] = preserved
        r['pass'] = bool(r['pass'] and preserved and transform_error < 1e-6 and log_ok and unchanged)
        r['wheel_contact_lost_count'] = sum('LOST' in e['type'] and any(p in audit['support_paths'].values() for p in e['paths']) for e in r['contact_events'])
        r['arm_ground_contact_count'] = sum(e['points'] > 0 and any('/Robot/xarm_' in p for p in e['paths']) for e in r['contact_events'])
        if name == 'body_forward_90':
            r['setup_note'] = 'One-time initial root yaw=90deg followed by zero-command settling; NOT achieved by yaw controller. Measured phase contains no pose writes.'
        path.write_text(json.dumps(r, indent=2)+'\n')
        rows[name] = dict(status='PASS' if r['pass'] else 'FAIL', **{k: r[k] for k in (
            'steps', 'command_body', 'mean_target_world', 'mean_actual_body_planar_velocity',
            'displacement_world_m', 'yaw_change_rad', 'max_abs_roll_deg', 'max_abs_pitch_deg',
            'max_root_z_deviation_m', 'wheel_contact_fraction', 'last_1s_wheel_contact_fraction',
            'arm_max_deviation_deg', 'minimum_wheel_bottom_z_m', 'post_solver_body_velocity_std',
            'flags', 'preservation_exact', 'transform_audit_max_error', 'max_abs_before_vz_wx_wy',
            'wheel_contact_lost_count', 'arm_ground_contact_count')})
        maximum['roll_deg'] = max(maximum['roll_deg'], r['max_abs_roll_deg'])
        maximum['pitch_deg'] = max(maximum['pitch_deg'], r['max_abs_pitch_deg'])
        maximum['z_deviation_m'] = max(maximum['z_deviation_m'], r['max_root_z_deviation_m'])
        maximum['arm_deviation_deg'] = max(maximum['arm_deviation_deg'], max(r['arm_max_deviation_deg']))
        if name != 'zero':
            maximum['motion_z_deviation_m'] = max(maximum['motion_z_deviation_m'], r['max_root_z_deviation_m'])
    clamp = json.loads((OUT/'beta2_clamp.json').read_text())
    np.savez_compressed(OUT/'beta2_clamp_trajectory.npz', command_body=[clamp['command']],
                        clamped_body=[clamp['clamped_body_target']], written_candidate_world=[clamp['full_world_target']],
                        physical_write=False)
    acceptance.update(tests=rows, clamp=clamp, maxima=maximum, logs=logs, full_log_review_pending=False,
                      protected_assets_and_beta1_unchanged=unchanged,
                      interface_scope='Nominal ideal pre-solver root-COM planar velocity target, yaw-projected body frame',
                      actual_velocity_note='Post-solver motion is affected by unchanged contact constraints; no compensation, model/friction edits or real-base identification.',
                      body_frame_90_setup='Initial pose only; not evidence of successful yaw actuation',
                      ground_contact_caveat='Reports include BOTH /World/Ground/geom and /World/Ground/collisionPlane, also present in alpha/beta1. Audit possible overlapping support constraints next; no ground edits this round.',
                      pass_test=bool(all(r['status']=='PASS' for r in rows.values()) and clamp['pass_test'] and log_ok and unchanged))
    acceptance.pop('log', None)  # replaced by complete, separately classified logs above
    (OUT/'beta2_acceptance.json').write_text(json.dumps(acceptance, indent=2)+'\n')
    print('BETA2_FINAL', acceptance['pass_test'], 'maxima', maximum)
    for name, row in rows.items():
        print(name, row['status'], row.get('mean_actual_body_planar_velocity'), row.get('displacement_world_m'), row.get('yaw_change_rad'))


if __name__ == '__main__':
    main()
