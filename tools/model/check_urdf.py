"""Validate the expanded model, and change only mesh filenames for Isaac."""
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
import json
import xml.etree.ElementTree as ET
from ament_index_python.packages import get_package_share_directory

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--v02', action='store_true')
args = parser.parse_args()
suffix = '_v02' if args.v02 else ''
path = MOBILE_MANIPULATOR_ROOT / f'generated/mobile_manipulator{suffix}.urdf'
tree = ET.parse(path)
root = tree.getroot()
links = {e.attrib['name']: e for e in root.findall('link')}
joints = {e.attrib['name']: e for e in root.findall('joint')}
assert len(links) == len(root.findall('link')), 'Duplicate links'
assert len(joints) == len(root.findall('joint')), 'Duplicate joints'
assert not any('xacro' in e.tag for e in root.iter()), 'Unexpanded Xacro'
parents = {}
joint_report = []
for name, joint in joints.items():
    parent, child = joint.find('parent').get('link'), joint.find('child').get('link')
    assert parent in links and child in links, name
    assert child not in parents, f'Multiple parents: {child}'
    parents[child] = parent
    joint_report.append(dict(name=name, type=joint.get('type'), parent=parent, child=child,
                             origin=joint.find('origin').attrib if joint.find('origin') is not None else {}))
roots = set(links) - set(parents)
assert roots == {'base_footprint'}, roots
for link in links:
    seen = set()
    node = link
    while node in parents:
        assert node not in seen, f'Cycle: {link}'
        seen.add(node)
        node = parents[node]
    assert node == 'base_footprint'
required = ['base_link', 'xarm_link_base'] + [f'xarm_link{i}' for i in range(1, 7)]
for wheel in ['front_left', 'front_right', 'back_left', 'back_right']:
    required.append(wheel + '_link')
    joint = joints[wheel + '_joint']
    assert joint.get('type') == 'fixed' and joint.find('parent').get('link') == 'base_link'
for i in range(1, 7):
    assert joints[f'xarm_joint{i}'].get('type') in ('revolute', 'continuous')
gripper = [name for name in links if 'gripper' in name or 'finger' in name or 'knuckle' in name]
assert gripper, 'Missing gripper'
required += gripper
for name in required:
    assert name in links and links[name].find('visual/geometry') is not None, f'Missing visual: {name}'
mount = [j for j in joint_report if j['parent'] == 'base_link' and j['child'] == 'xarm_link_base']
assert len(mount) == 1 and mount[0]['type'] == 'fixed', mount
meshes = []
for mesh in root.findall('.//mesh'):
    uri = mesh.get('filename')
    if uri.startswith('package://'):
        package, relative = uri[len('package://'):].split('/', 1)
        actual = Path(get_package_share_directory(package)) / relative
    else:
        actual = Path(uri.removeprefix('file://'))
        if not actual.is_absolute():
            actual = path.parent / actual
    actual = actual.resolve()
    assert actual.is_file() and actual.stat().st_size > 0, f'Missing mesh: {uri} -> {actual}'
    meshes.append(dict(uri=uri, resolved=str(actual), scale=mesh.get('scale', '1 1 1')))
    mesh.set('filename', str(actual))
output = MOBILE_MANIPULATOR_ROOT / f'generated/mobile_manipulator{suffix}_isaac.urdf'
tree.write(output, encoding='utf-8', xml_declaration=True)
report = dict(links=len(links), joints=len(joints), root=sorted(roots),
              visuals=len(root.findall('.//visual')), mesh_references=len(meshes),
              unique_meshes=len({m['resolved'] for m in meshes}), mount=mount,
              gripper_links=gripper, link_names=list(links), joint_details=joint_report, meshes=meshes)
(MOBILE_MANIPULATOR_ROOT / f'generated/urdf_validation{suffix}.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: v for k, v in report.items() if k not in ('meshes', 'joint_details', 'link_names')}, indent=2))
print(f'PASS: connected tree, required visuals, all mesh files; Isaac URDF: {output}')
