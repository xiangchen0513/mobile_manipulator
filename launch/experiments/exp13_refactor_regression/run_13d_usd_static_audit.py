"""exp13 任务 13D（离线 USD 部分）：核查平行夹爪碰撞体、手指开闭方向、腕部相机挂载、麦轮组、单位与关节映射。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.config.gripper_cfg import get_gripper_cfg
from mobile_manipulator.project_paths import KINEMATICS_URDF, MERGED_FRAMES_PATH

ARM_JOINT_NAMES = list(ARM_CONTROL_CFG.joint_names)


def audit_usd_assets() -> dict[str, Any]:
    parallel_path = ROOT / 'description/parallel_gripper.usda'
    legacy_path = ROOT / 'assets/mobile_manipulator_v02_collisionfix.usd'
    stage = Usd.Stage.Open(str(parallel_path))
    assert stage is not None, f'Failed to open {parallel_path}'
    cfg = get_gripper_cfg('parallel')
    xf = UsdGeom.XformCache()

    # 1) Stage units & up-axis
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    up_axis = str(UsdGeom.GetStageUpAxis(stage))

    # 2) Joints & arm joint mapping vs ARM_JOINT_NAMES and kinematics_v02.urdf
    usd_joints: list[dict[str, Any]] = []
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.Joint):
            jtype = p.GetTypeName()
            j = UsdPhysics.Joint(p)
            body0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
            body1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
            info: dict[str, Any] = {
                'name': p.GetName(),
                'path': str(p.GetPath()),
                'type': jtype,
                'body0': body0,
                'body1': body1,
            }
            if p.IsA(UsdPhysics.PrismaticJoint):
                pj = UsdPhysics.PrismaticJoint(p)
                rot0 = pj.GetLocalRot0Attr().Get()
                axis_vec = Gf.Rotation(rot0).TransformDir(Gf.Vec3d(0, 1, 0))
                info.update({
                    'axis': str(pj.GetAxisAttr().Get()),
                    'lower_limit_m': float(pj.GetLowerLimitAttr().Get()),
                    'upper_limit_m': float(pj.GetUpperLimitAttr().Get()),
                    'transformed_axis_xyz': [round(float(axis_vec[i]), 6) for i in range(3)],
                    'has_linear_drive': bool(p.HasAPI(UsdPhysics.DriveAPI, 'linear')),
                    'mimic_gearing': (
                        float(p.GetAttribute('physxMimicJoint:rotX:gearing').Get())
                        if p.HasAttribute('physxMimicJoint:rotX:gearing') else None
                    ),
                })
                if p.HasAPI(UsdPhysics.DriveAPI, 'linear'):
                    drv = UsdPhysics.DriveAPI(p, 'linear')
                    info['drive'] = {
                        'type': str(drv.GetTypeAttr().Get()),
                        'stiffness': float(drv.GetStiffnessAttr().Get()),
                        'damping': float(drv.GetDampingAttr().Get()),
                        'max_force': float(drv.GetMaxForceAttr().Get()),
                    }
            elif p.IsA(UsdPhysics.RevoluteJoint):
                rj = UsdPhysics.RevoluteJoint(p)
                info.update({
                    'axis': str(rj.GetAxisAttr().Get()),
                    'lower_limit_deg': float(rj.GetLowerLimitAttr().Get()),
                    'upper_limit_deg': float(rj.GetUpperLimitAttr().Get()),
                })
            usd_joints.append(info)

    usd_joint_names = [j['name'] for j in usd_joints]
    urdf_tree = ET.parse(KINEMATICS_URDF)
    urdf_arm_joints = [
        el.attrib['name']
        for el in urdf_tree.getroot().findall('joint')
        if el.attrib.get('type') == 'revolute' and el.attrib['name'] in ARM_JOINT_NAMES
    ]

    # 3) Gripper finger colliders & open/close mapping
    base_l6 = stage.GetPrimAtPath('/car_with_xarm/xarm_link6')
    T_w_l6 = np.array(xf.GetLocalToWorldTransform(base_l6))
    T_l6_w = np.linalg.inv(T_w_l6)
    fingers: dict[str, Any] = {}
    for side in ('left', 'right'):
        fprim = stage.GetPrimAtPath(f'/car_with_xarm/xarm_{side}_finger')
        T_w_f = np.array(xf.GetLocalToWorldTransform(fprim))
        rel = T_w_f @ T_l6_w  # row-vector USD convention: translation in row 3
        colliders = [
            {
                'path': str(v.GetPath()),
                'name': v.GetName(),
                'approximation': str(UsdPhysics.MeshCollisionAPI(v).GetApproximationAttr().Get())
                if v.HasAPI(UsdPhysics.MeshCollisionAPI) else None,
                'purpose': str(UsdGeom.Imageable(v).GetPurposeAttr().Get()),
            }
            for v in Usd.PrimRange(fprim, Usd.TraverseInstanceProxies())
            if v.HasAPI(UsdPhysics.CollisionAPI)
        ]
        legacy_col_active = bool(stage.GetPrimAtPath(f'/car_with_xarm/xarm_{side}_finger/collisions').IsActive())
        visual_has_physics = any(
            v.HasAPI(UsdPhysics.CollisionAPI) or v.HasAPI(UsdPhysics.RigidBodyAPI)
            for v in Usd.PrimRange(stage.GetPrimAtPath(f'/car_with_xarm/xarm_{side}_finger/visuals'), Usd.TraverseInstanceProxies())
        )
        fingers[side] = {
            'rel_pos_in_link6_m': [round(float(x), 6) for x in rel[3, :3]],
            'active_colliders': colliders,
            'legacy_collisions_active': legacy_col_active,
            'visual_has_physics_api': visual_has_physics,
        }

    # 4) Wrist camera mount check
    cam_prims = [
        p for p in stage.Traverse()
        if any(tok in str(p.GetPath()).lower() for tok in ('camera', 'd435', 'realsense'))
    ]
    cam_mount = []
    for cp in cam_prims[:12]:
        T_wc = np.array(xf.GetLocalToWorldTransform(cp))
        rel_c = T_wc @ T_l6_w
        cam_mount.append({
            'path': str(cp.GetPath()),
            'type': cp.GetTypeName(),
            'rel_pos_in_link6_m': [round(float(x), 6) for x in rel_c[3, :3]],
        })

    # 5) Wheel colliders vs merged_frames.json
    frames_meta = {f['frame']: f for f in json.loads(MERGED_FRAMES_PATH.read_text(encoding='utf-8'))['frames']}
    root_prim = next(p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    T_w_root = np.array(xf.GetLocalToWorldTransform(root_prim))
    T_root_w = np.linalg.inv(T_w_root)
    wheels = []
    for p in stage.Traverse():
        if p.IsA(UsdGeom.Cylinder) and p.HasAPI(UsdPhysics.CollisionAPI):
            cyl = UsdGeom.Cylinder(p)
            T_wp = np.array(xf.GetLocalToWorldTransform(p))
            rel_pos = (T_wp @ T_root_w)[3, :3]
            matched = [
                w for w in ('front_left_link', 'front_right_link', 'back_left_link', 'back_right_link')
                if np.allclose(rel_pos, frames_meta[w]['merged_transform']['translation'], atol=1e-4)
            ]
            wheels.append({
                'path': str(p.GetPath()),
                'matched_wheel': matched[0] if len(matched) == 1 else None,
                'pos_in_root_m': [round(float(x), 6) for x in rel_pos],
                'radius_m': round(float(cyl.GetRadiusAttr().Get()), 6),
                'height_m': round(float(cyl.GetHeightAttr().Get()), 6),
            })

    return {
        'parallel_usd_path': str(parallel_path.relative_to(ROOT)),
        'legacy_usd_path': str(legacy_path.relative_to(ROOT)),
        'units': {
            'meters_per_unit': meters_per_unit,
            'up_axis': up_axis,
            'is_si_z_up': (abs(meters_per_unit - 1.0) < 1e-9 and up_axis == 'Z'),
        },
        'joint_mapping': {
            'usd_joint_count': len(usd_joints),
            'arm_joints_expected': list(ARM_JOINT_NAMES),
            'arm_joints_in_usd': [n for n in ARM_JOINT_NAMES if n in usd_joint_names],
            'arm_joints_in_urdf': urdf_arm_joints,
            'arm_mapping_exact_match': (
                [n for n in ARM_JOINT_NAMES if n in usd_joint_names] == list(ARM_JOINT_NAMES)
                and urdf_arm_joints == list(ARM_JOINT_NAMES)
            ),
            'joints': usd_joints,
        },
        'parallel_gripper_audit': {
            'driver_joint': cfg.driver_joint_name,
            'follower_joints': list(cfg.follower_joint_names),
            'minimum_gap_m': float(cfg.minimum_gap),
            'q_max_m': float(cfg.q_max),
            'max_gap_m': round(float(cfg.minimum_gap + 2.0 * cfg.q_max), 6),
            'tcp_position_in_link6_m': list(cfg.tcp_position),
            'fingers': fingers,
        },
        'camera_mount_prims': cam_mount,
        'wheel_colliders': wheels,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    rep = audit_usd_assets()
    assert rep['units']['is_si_z_up']
    assert rep['joint_mapping']['arm_mapping_exact_match']
    assert len(rep['wheel_colliders']) == 4
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[13D-USD] ALL STATIC USD CHECKS PASSED -> {args.out}')


if __name__ == '__main__':
    main()
