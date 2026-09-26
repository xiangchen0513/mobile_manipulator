"""Audit declared URDF inertials without changing the model (stdlib only)."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

WHEELS = {'front_left_link', 'front_right_link', 'back_left_link', 'back_right_link'}
ARM = {'xarm_link_base', *(f'xarm_link{i}' for i in range(1, 7))}
GRIPPER = {'xarm_xarm_gripper_base_link', *(f'xarm_{side}_{part}' for side in ('left', 'right') for part in ('outer_knuckle', 'inner_knuckle', 'finger'))}
GROUPS = ('chassis', 'wheels', 'xarm6', 'gripper', 'sensors', 'other_fixed')

def group(name):
    if name in WHEELS: return 'wheels'
    if name in ARM: return 'xarm6'
    if name in GRIPPER: return 'gripper'
    if name in {'livox_frame', 'imu_link'} or name.startswith('xarm_camera_'): return 'sensors'
    if name in {'base_footprint', 'base_link', 'board', 'support'}: return 'chassis'
    if name in {'xarm_link_eef', 'xarm_link_tcp'}: return 'other_fixed'
    raise ValueError(f'Unclassified link: {name}')

def audit(path):
    root = ET.parse(path).getroot()
    records = []
    for link in root.findall('link'):
        name = link.get('name')
        item = dict(link=name, group=group(name), inertial=None)
        inertial = link.find('inertial')
        if inertial is not None:
            origin = inertial.find('origin')
            vector = lambda key: [float(v) for v in (origin.get(key, '0 0 0') if origin is not None else '0 0 0').split()]
            tensor = {key: float(inertial.find('inertia').get(key)) for key in ('ixx', 'ixy', 'ixz', 'iyy', 'iyz', 'izz')}
            item['inertial'] = dict(mass_kg=float(inertial.find('mass').get('value')), origin_xyz_m=vector('xyz'), origin_rpy_rad=vector('rpy'), inertia_kg_m2=tensor)
        records.append(item)
    return records

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('urdf', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--compare', type=Path, help='Verify another URDF has identical inertials')
    args = parser.parse_args()
    records = audit(args.urdf)
    if args.compare:
        assert records == audit(args.compare), 'URDF inertials differ'
    totals = {g: math.fsum(r['inertial']['mass_kg'] for r in records if r['group'] == g and r['inertial']) for g in GROUPS}
    total = math.fsum(totals.values())
    non_arm = total - totals['xarm6'] - totals['gripper']
    summary = dict(group_mass_kg=totals, A_total_mass_kg=total, B_xarm_mass_kg=totals['xarm6'], C_gripper_mass_kg=totals['gripper'], D_chassis_wheels_accessories_mass_kg=non_arm, target_total_mass_kg=28.5, target_non_arm_mass_kg=28.5-totals['xarm6']-totals['gripper'], required_non_arm_increase_kg=28.5-total)
    report = dict(source=str(args.urdf.resolve()), source_sha256=hashlib.sha256(args.urdf.read_bytes()).hexdigest(), compared_inertials_equal=str(args.compare) if args.compare else None, units={'mass':'kg', 'origin':'m', 'inertia':'kg*m^2'}, note='Declared URDF mass only. Missing inertials are not assigned zero physical mass; importer defaults are excluded. D includes all links except xArm base/link1..6 and seven gripper links.', link_count=len(records), inertial_link_count=sum(r['inertial'] is not None for r in records), summary=summary, links=records)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    for g in GROUPS:
        print(f'[{g}] {totals[g]:.9f} kg')
        for r in records:
            if r['group'] == g:
                print(r['link'], json.dumps(r['inertial']) if r['inertial'] else 'NO INERTIAL (importer defaults excluded)')
    print(json.dumps(summary, indent=2))
    print(f'Report: {args.output}')
