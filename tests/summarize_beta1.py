"""Finalize beta1 acceptance after Kit exits, including the complete console log."""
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

import json
from dataclasses import asdict
import hashlib
import numpy as np
from tools.diagnostics.audit_beta1_sources import asset_hashes
from tests.support.beta1_metrics import log_diagnostics

from mobile_manipulator.config import ARM_CONTROL_CFG, ARM_CONFIGURATION_SOURCE
OUT = MOBILE_MANIPULATOR_ROOT/'generated'


def main():
    log = log_diagnostics(OUT/'beta1_arm_control.log')
    summary = json.loads((OUT/'beta1_run_summary.json').read_text())
    source = json.loads((OUT/'beta1_source_audit.json').read_text())
    runtime = json.loads((OUT/'beta1_runtime_audit.json').read_text())
    result = dict(log=log, runtime_mass_kg=runtime['mass_kg'],
                  alpha_assets_unchanged=asset_hashes() == source['alpha_asset_sha256'],
                  phases={}, gripper_audit='beta1_gripper_audit.json')
    clean = not log['physx_errors'] and not log['invalid_physics_lines']
    result.update(arm_control_config=asdict(ARM_CONTROL_CFG), arm_configuration_source=ARM_CONFIGURATION_SOURCE,
                  arm_configuration_sha256=hashlib.sha256((MOBILE_MANIPULATOR_ROOT/ARM_CONFIGURATION_SOURCE).read_bytes()).hexdigest(),
                  change_kind='acceptance semantics redesign only; current-home regression; no controller/actuator/physics change', arm_mount=runtime['arm_mount'],
                  arm_initial_joint_pos_rad=list(ARM_CONTROL_CFG.initial_joint_pos),
                  arm_initialization=runtime.get('arm_initialization'),
                  previous_acceptance='generated/beta1_acceptance_redesign/previous/beta1_acceptance.json',
                  schema_version=summary.get('schema_version',1),
                  initialization=dict(passed=summary.get('initialization_passed',False),
                                      verification=runtime.get('arm_initialization')),
                  reference_context=summary.get('reference_context'),
                  acceptance_source_sha256=summary.get('acceptance_source_sha256'),
                  pass_test_scope='current nonzero-home platform simulation acceptance; not real dynamics or task accuracy')
    clean &= not log['actuator_warnings'] and not log['joint_limit_warnings']
    for label in summary['phases']:
        path = OUT/f'beta1_arm_{label}.json'
        r = json.loads(path.read_text())
        r['complete_run_log'] = log
        r['pass'] = bool(r['pass'] and clean)
        # Distinguish actual wheel contact continuity from eventual support.
        paths = runtime['support_collider_paths']
        wheel_events = [e for e in r['ground_contact_events'] if any(p in paths.values() for p in e['paths'])]
        r['wheel_contact_lost_events'] = [e for e in wheel_events if 'LOST' in e['event']]
        data = np.load(OUT/f'beta1_arm_{label}_trajectory.npz')
        contact = data['wheel_contact']
        start = 60 if label == 'hold' else 0  # hold includes intentional initial free fall
        r['wheel_contact_fraction_after_initial_drop'] = contact[start:].mean(axis=0).tolist()
        r['all_wheels_continuous_contact_after_initial_drop'] = bool(contact[start:].all())
        r['contact_coverage_note'] = 'Fraction tracks FOUND/PERSIST until LOST; sleeping contacts retain their state. Hold excludes first 0.5 s free fall.'
        (path).write_text(json.dumps(r, indent=2)+'\n')
        joints = r['joints']
        result['phases'][label] = dict(
            passed=r['pass'], steps=r['steps'],
            max_steady_state_error_rad=max(j['steady_state_mean_absolute_error_rad'] for j in joints),
            max_final_absolute_error_rad=max(j['final_absolute_error_rad'] for j in joints),
            max_overshoot_rad=max((j['max_overshoot_rad'] or 0) for j in joints),
            max_joint_velocity_rad_s=max(j['max_abs_velocity_rad_s'] for j in joints),
            max_settling_time_s=max((j['settling_time_s'] or 0) for j in joints),
            all_joints_settled=all(j['settling_time_s'] is not None for j in joints),
            max_abs_roll_deg=r['max_abs_roll_deg'], max_abs_pitch_deg=r['max_abs_pitch_deg'],
            max_root_z_deviation_m=r['max_root_z_deviation_m'], final_xy_drift_m=r['final_xy_drift_m'],
            last_1s_xy_drift_m=r['last_1s_xy_drift_m'], last_1s_z_range_m=r['last_1s_z_range_m'],
            final_root_xyz=r['final_root_xyz'], minimum_wheel_bottom_z_m=r['minimum_wheel_bottom_z_m'],
            all_wheels_continuous_contact=r['all_wheels_continuous_contact_after_initial_drop'],
            minimum_arm_mesh_z_m=r['minimum_arm_collision_mesh_z_m'],
            arm_ground_contact_count=len(r['arm_ground_contact_events']), flags=r['flags'])
        result['phases'][label]['status'] = 'PASS' if r['pass'] else 'FAIL'
        result['phases'][label]['alpha_behavior_gate'] = r.get('alpha_behavior_gate')
        result['phases'][label]['alpha_behavior_gate_role'] = r.get('alpha_behavior_gate_role')
        result['phases'][label]['acceptance_v2'] = r.get('acceptance_v2')
        result['phases'][label]['raw_physx_joint_vel'] = dict(
            max_abs_rad_s=result['phases'][label]['max_joint_velocity_rad_s'],
            role='raw solver state; legacy max_joint_velocity_rad_s alias is NOT a settling gate')
        result['phases'][label]['joint_metrics'] = joints
        if label == 'hold':
            response = r['acceptance_v2']['position_response']
            result['startup_transient'] = dict(passed=r['acceptance_v2']['safety_pass'] and response['settling']['passed'],
                peak_error_rad=response['peak_error_rad'], peak_time_s=response['peak_time_s'],
                settling=response['settling'], historical_reference=r['historical_reference'])
            result['settled_hold'] = response
            result['historical_reference'] = r['historical_reference']
        elif label == 'return_home':
            target_correct = bool(np.allclose([j['target_rad'] for j in joints],ARM_CONTROL_CFG.initial_joint_pos,
                                  atol=runtime['arm_initialization']['atol'],rtol=runtime['arm_initialization']['rtol']))
            result['return_home'] = dict(passed=r['pass'] and target_correct, target_matches_config=target_correct,
                                         position_response=r['acceptance_v2']['position_response'])
        else:
            result.setdefault('dynamic_tracking',{})[label] = r['acceptance_v2']
    gripper = dict(urdf=source['gripper'], runtime=[], usd={})
    for i, name in enumerate(runtime['joint_names']):
        if name in [r['name'] for r in source['arm']]:
            continue
        gripper['runtime'].append(dict(name=name, **{k: v[i] for k, v in runtime['runtime_all_joints'].items()}))
        gripper['usd'][name] = runtime['usd_joint_schemas'][name]
    gripper['notes'] = [
        'One driven joint plus five existing PhysxMimicJointAPI followers; fixed-tendon count zero is not loss of mimic.',
        'URDF follower multiplier +1; USD mimic gearing -1 uses a different constraint convention; unchanged.',
        'Followers have zero runtime stiffness/damping/maxForce and effectively unbounded runtime velocity (~5.94e36), despite URDF velocity 2 rad/s. Retained unchanged; a future gripper stage must inspect this.',
        'All six URDF gripper limits are [0, .85] rad. Beta1 exposes no six-dimensional gripper command.',
    ]
    (OUT/'beta1_gripper_audit.json').write_text(json.dumps(gripper, indent=2)+'\n')
    result['pass'] = bool(summary['pass_all_requested'] and result['initialization']['passed']
                          and result.get('return_home',{}).get('passed',False)
                          and result['alpha_assets_unchanged'] and clean
                          and len(result['phases']) == 5 and all(r['passed'] for r in result['phases'].values()))
    result['pass_test'] = result['pass']
    for label in ('hold', 'single_joint', 'reverse', 'multi_joint', 'return_home'):
        result['phases'].setdefault(label, dict(passed=False, status='NOT_RUN'))
    (OUT/'beta1_acceptance.json').write_text(json.dumps(result, indent=2)+'\n')
    summary['final_acceptance'] = 'beta1_acceptance.json'
    summary['log'] = log
    summary['pass_all_requested'] = result['pass']
    (OUT/'beta1_run_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
