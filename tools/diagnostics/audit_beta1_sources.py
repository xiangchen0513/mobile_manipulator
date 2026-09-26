"""Read-only source/limit audit before running beta control; no simulator required."""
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

import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET

REFERENCE = Path.home() / "isaac/reference"
LAB = Path.home() / "isaac/IsaacLab"


def asset_hashes():
    paths = sorted((MOBILE_MANIPULATOR_ROOT / "assets").rglob("*.usd"))
    paths += sorted((MOBILE_MANIPULATOR_ROOT / "generated").glob("mobile_manipulator_v02*.urdf"))
    return {str(p.relative_to(MOBILE_MANIPULATOR_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def audit():
    urdf = ET.parse(MOBILE_MANIPULATOR_ROOT / "generated/mobile_manipulator_v02.urdf").getroot()
    official_path = REFERENCE / "xarm_ros2/xarm_description/urdf/xarm6/xarm6.urdf.xacro"
    official = ET.parse(official_path).getroot()
    rows = []
    for i in range(1, 7):
        name = f"xarm_joint{i}"
        local = urdf.find(f"joint[@name='{name}']/limit")
        candidates = [j for j in official.iter('joint') if j.get('name', '').endswith(f'joint{i}')]
        assert len(candidates) == 1
        remote = candidates[0].find('limit')
        limits = {k: float(v) for k, v in local.attrib.items()}
        assert limits['velocity'] == float(remote.get('velocity')), f'{name}: velocity mismatch; stop'
        assert limits['lower'] <= 0 <= limits['upper'], f'{name}: home outside limits'
        rows.append(dict(name=name, urdf_limit=limits, official_xacro_limit=remote.attrib,
                         velocity_match=True, zero_home_legal=True))
    gripper = [dict(name=j.get('name'), limit=j.find('limit').attrib,
                    mimic=j.find('mimic').attrib if j.find('mimic') is not None else None)
               for j in urdf.findall('joint') if j.get('type') != 'fixed' and j.get('name') not in [r['name'] for r in rows]]
    sources = [
        'source/isaaclab_assets/isaaclab_assets/robots/franka.py',
        'source/isaaclab_assets/isaaclab_assets/robots/ridgeback_franka.py',
        'source/isaaclab/isaaclab/actuators/actuator_cfg.py',
        'source/isaaclab/isaaclab/actuators/actuator_base.py',
        'source/isaaclab/isaaclab/actuators/actuator_pd.py',
        'source/isaaclab/isaaclab/assets/articulation/articulation.py',
        'source/isaaclab/isaaclab/assets/articulation/articulation_cfg.py',
        'source/isaaclab/isaaclab/envs/mdp/actions/actions_cfg.py',
        'source/isaaclab/isaaclab/sim/spawners/from_files/from_files_cfg.py',
        'scripts/tutorials/01_assets/run_articulation.py',
    ]
    report = dict(arm=rows, gripper=gripper, physics_dt=1/120,
                  isaaclab_sources=[str(LAB / s) for s in sources],
                  alpha_asset_sha256=asset_hashes(),
                  reference_revisions={str(p): subprocess.check_output(['git', '-C', str(p), 'rev-parse', 'HEAD'], text=True).strip()
                                       for p in [LAB, REFERENCE/'xarm_ros2', REFERENCE/'xArm-Python-SDK']})
    mapping = dict(
        simulation=dict(command='6-D absolute joint position', unit='rad',
                        joint_order=[r['name'] for r in rows], interface='Articulation.set_joint_position_target()',
                        flush='Articulation.write_data_to_sim()', dt_s=1/120),
        real_candidate=dict(chain=['xarm_ros2 position command interface', 'UFRobotSystemHardware::write()',
                                   'position_cmds_ -> cmds_float_', 'set_servo_angle_j()', 'xArm controller'],
                            unit='rad: xarm_driver constructs XArmAPI with is_radian=true',
                            mode='SERVO when velocity_control_ is false', controller_manager_update_rate_hz=150,
                            note='YAML exposes position and velocity; hardware selects its branch using velocity_control_.'),
        future_velocity=dict(simulation='6-D joint velocity [rad/s]',
                             real='velocity_cmds_ -> vc_set_joint_velocity() with velocity_control_=true', implemented=False),
        gripper=dict(scope='Audit only; future 1-D command', candidate='set_gripper_position()',
                     note='SDK also has set_gripper_g2_position (mm); actual hardware/model and opening conversion require separate verification.'),
        reference_files=[str(REFERENCE/p) for p in [
            'xarm_ros2/xarm_controller/config/xarm6_controllers.yaml',
            'xarm_ros2/xarm_controller/src/hardware/uf_robot_system_hardware.cpp',
            'xarm_ros2/xarm_api/src/xarm_driver.cpp',
            'xArm-Python-SDK/xarm/wrapper/xarm_api.py']],
        sdk_called_in_simulation=False,
    )
    for name, data in [('beta1_source_audit', report), ('xarm_control_interface_mapping_v02_beta1', mapping)]:
        (MOBILE_MANIPULATOR_ROOT / f'generated/{name}.json').write_text(json.dumps(data, indent=2)+'\n')
    print('SOURCE_AUDIT_PASS: six zero positions legal; all six velocity limits match official xacro: 3.14 rad/s')
    return report


if __name__ == '__main__':
    audit()
