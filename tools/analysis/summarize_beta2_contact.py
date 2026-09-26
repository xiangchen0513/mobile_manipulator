"""Summarize runtime contact identities, effective materials, and A/B impulses."""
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

from collections import defaultdict
import hashlib
import json
import numpy as np
from tests.summarize_beta2 import scan_log

OUT = MOBILE_MANIPULATOR_ROOT/'generated/beta2_contact'
VARIANTS = ('original_original', 'single_original', 'single_zero', 'single_low')


def main():
    final = dict(variants={}, combine_rule_source='https://nvidia-omniverse.github.io/PhysX/physx/5.1.0/_build/physx/latest/struct_px_combine_mode.html',
                 interpretation='Runtime-only diagnostic; no production asset/controller edits')
    for variant in VARIANTS:
        path = OUT/f'{variant}_summary.json'
        if not path.exists():
            continue
        summary = json.loads(path.read_text()); audit = summary['audit']
        log = OUT/f'{variant}.log'
        if not log.exists():log = OUT/f'{variant}_audit.log'
        row = dict(error=summary['error'], protected_unchanged=summary['protected_hashes_unchanged'],
                   runtime_stats=audit['runtime_stats'], log=scan_log(log), phases={}, ground_identities={})
        rank = {'average': 0, 'min': 1, 'multiply': 2, 'max': 3}
        row['effective_pair_parameters'] = []
        for wheel, props in audit['wheels_after'].items():
            wm = props['material']
            for g in audit['ground_after']:
                if not g['collision_enabled']:continue
                # PhysX runtime paths take precedence over visual-only USD bindings.
                gm = g['material']
                if gm['static_friction'] is None:
                    gm = audit['wheels_before'][wheel]['material']
                mode = max((wm['friction_combine'], gm['friction_combine']), key=rank.get)
                combine = {'average': lambda a,b:(a+b)/2, 'min': min, 'max': max, 'multiply': lambda a,b:a*b}[mode]
                row['effective_pair_parameters'].append(dict(
                    wheel=wheel, ground=g['path'], wheel_material=wm['binding'], ground_material=gm['binding'],
                    wheel_mu_s=wm['static_friction'], wheel_mu_d=wm['dynamic_friction'],
                    ground_mu_s=gm['static_friction'], ground_mu_d=gm['dynamic_friction'], mode=mode,
                    effective_static=combine(wm['static_friction'], gm['static_friction']),
                    effective_dynamic=combine(wm['dynamic_friction'], gm['dynamic_friction']),
                    restitution=0., evidence='USD resolved material + PhysX get_materials_paths + shape material tensors + PxCombineMode rule'))
        for name, report in summary['phases'].items():
            detail = json.loads((OUT/f'{variant}_{name}.json').read_text())
            trajectory = np.load(OUT/f'{variant}_{name}_trajectory.npz')
            torque = []
            ground_impulses = defaultdict(lambda: [0., 0.])
            for frame in detail['contact_reports']:
                origin = trajectory['root_pose_wxyz'][frame['step'], :3]
                tz = 0.
                for pair in frame['pairs']:
                    ground = pair['ground']; gi = pair['collider_paths'].index(ground)
                    identity = dict(collider_id=pair['collider_ids'][gi], actor_id=pair['actor_ids'][gi],
                                    actor_path=pair['actor_paths'][gi], stage_id=pair['stage_id'])
                    row['ground_identities'][ground] = identity
                    for point in pair['points']:ground_impulses[ground][0] += point['normal_impulse']
                    for anchor in pair['friction_anchors']:
                        impulse = np.asarray(anchor['impulse'])
                        position = anchor['position']
                        tz += (position[0]-origin[0])*impulse[1]-(position[1]-origin[1])*impulse[0]
                        ground_impulses[ground][1] += float(np.linalg.norm(impulse))
                torque.append(tz)
            # Positive scalar sum of anchor impulse magnitudes; NOT magnitude of net vector.
            brief = {k: report[k] for k in (
                'steps', 'command', 'physical_pass', 'mean_actual_body_planar_velocity', 'pre_step_wz_mean',
                'yaw_change_rad', 'final_rpy_deg', 'xy_displacement_m', 'max_abs_roll_deg', 'max_abs_pitch_deg',
                'max_root_z_deviation_m', 'final_root_xyz', 'wheel_contact_fraction', 'arm_max_deviation_deg',
                'average_normal_impulse_Ns', 'average_friction_anchor_impulse_Ns', 'flags')}
            brief['mean_friction_angular_impulse_about_root_z_Nms'] = float(np.mean(torque))
            brief['per_ground_mean_impulses_normal_tangent_Ns'] = {g: [v/report['steps'] for v in values] for g, values in ground_impulses.items()}
            brief['write_readback_max_error'] = float(np.abs(trajectory['pre_step_readback']-trajectory['written_root_velocity']).max())
            brief['yaw_delta_deg'] = float(np.rad2deg(report['yaw_change_rad']))
            if 'settle' not in name:
                row['phases'][name] = brief
        final['variants'][variant] = row
    final['identity_note'] = 'Stage-scoped contact collider/actor handles, not exposed C++ PxShape pointers. Separate static actors + mesh/plane runtime shapes + simultaneous contact impulses establish two physical colliders.'
    final['single_ground_note'] = 'collisionEnabled=False leaves geom registered in runtime shape statistics; only collisionPlane participates in contact reports.'
    final['slip_claim'] = 'Strong inference only: no explicit static/sliding mode flag available in full contact report.'
    final['recommendation'] = 'Candidate: single active ground + scene runtime wheel-only effective zero tangential friction (min combine), keep controller mathematical and asset unchanged. Not promoted this round.'
    (OUT/'contact_diagnostic_summary.json').write_text(json.dumps(final, indent=2)+'\n')
    for v, r in final['variants'].items():
        print(v, 'error', r['error'], 'unchanged', r['protected_unchanged'])
        for n, p in r['phases'].items():
            print(n, 'actual', p['mean_actual_body_planar_velocity'], 'yaw_deg', p['yaw_delta_deg'],
                  'Jn/Jt', p['average_normal_impulse_Ns'], p['average_friction_anchor_impulse_Ns'])


if __name__ == '__main__':main()
