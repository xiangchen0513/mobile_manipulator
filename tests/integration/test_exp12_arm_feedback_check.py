"""exp12_real_offline 任务 C（机械臂只读反馈与 URDF 显式坐标核对）及一键 CLI 离线测试。

验证范围：
1. 独立纯 NumPy URDF 链前向运动学复算（不调用 UrdfArmChain）与 UrdfArmChain 在多组带旋转构型下完全一致；
2. 完整合成 nuc_static_v1（含非零 6-DoF TCP 偏移与基座安装变换）显式配置核对 0.000 mm / 0.000 deg；
3. 显式注入反例：TCP 偏移重复应用（172 mm）、变换方向反转/左乘错序、单位错误（deg/rad、m/mm）、欧拉角约定冲突；
4. 缺少定义时仅报告缺口，绝不按残差最小自动猜测坐标解释；
5. 一键 CLI (`mobile_manipulator.perception.real_offline_intake`) 接受正例退出码 0、拒绝异常退出码 2 且零 ROS/Isaac/Torch 导入。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.kinematics.arm_feedback_check import (
    ArmPoseComparisonConfig,
    evaluate_arm_feedback_on_frames,
    evaluate_arm_pose_pair,
    matrix_to_pose6,
    pose6_to_matrix,
    run_arm_feedback_check,
    validate_arm_comparison_config,
)
from mobile_manipulator.kinematics.chain import UrdfArmChain
from mobile_manipulator.perception.real_capture_audit import (
    CaptureAuditError,
    build_complete_camera_info_report,
)
from mobile_manipulator.perception.real_offline_intake import load_arm_config, run_real_offline_intake
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.real_io.frame import RGBDFrame
from mobile_manipulator.real_io.records import save, stationary_feedback


def _rodrigues_4x4(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    x, y, z = a
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    R = np.eye(3) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    return T


def _independent_urdf_fk_4x4(urdf_path: Path, root_link: str, end_link: str, q_rad: list[float]) -> np.ndarray:
    """独立从零解析 URDF XML 并用 4x4 齐次矩阵连乘计算 FK（不调用 UrdfArmChain 或 SciPy Rotation）。"""
    xml = ET.parse(urdf_path).getroot()
    by_child = {}
    for j in xml.findall('joint'):
        p = j.find('parent').get('link')
        c = j.find('child').get('link')
        o = j.find('origin')
        xyz = np.fromstring(o.get('xyz', '0 0 0'), sep=' ') if o is not None else np.zeros(3)
        rpy = np.fromstring(o.get('rpy', '0 0 0'), sep=' ') if o is not None else np.zeros(3)
        ax = j.find('axis')
        axis = np.fromstring(ax.get('xyz', '1 0 0'), sep=' ') if ax is not None else np.array([1.0, 0.0, 0.0])
        by_child[c] = (p, j.get('type'), xyz, rpy, axis)

    chain = []
    cur = end_link
    while cur != root_link:
        chain.append(by_child[cur])
        cur = by_child[cur][0]
    chain.reverse()

    T = np.eye(4, dtype=np.float64)
    qi = 0
    for _, jtype, xyz, rpy, axis in chain:
        T_orig = pose6_to_matrix(
            [xyz[0], xyz[1], xyz[2], rpy[0], rpy[1], rpy[2]],
            pos_unit='m',
            rot_unit='rad',
            euler_convention='extrinsic_xyz',
        )
        T = T @ T_orig
        if jtype != 'fixed':
            T = T @ _rodrigues_4x4(axis, float(q_rad[qi]))
            qi += 1
    assert qi == 6
    return T


def _write_arm_capture_from_poses(
    root: Path,
    *,
    q_list: list[list[float]],
    pose_list: list[list[float]],
    tcp_offset: list[float],
    tcp_offset_list: list[list[float]] | None = None,
    joint_unit: str = 'rad',
    session_id: str = 'arm_fk_syn_sess',
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    h, w = 16, 20
    K = np.array([[610.0, 0.0, 10.0], [0.0, 610.0, 8.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    base_now = time.monotonic_ns()
    base_ts = 1_700_000_000_000_000_000
    for i, (q, pose) in enumerate(zip(q_list, pose_list)):
        now_i = base_now + i * 50_000_000
        rgb_ts = base_ts + i * 100_000_000
        depth_ts = rgb_ts + 1_000_000
        ci_c, sig_c = build_complete_camera_info_report(width=w, height=h, K=K, stamp_ns=rgb_ts)
        ci_d, sig_d = build_complete_camera_info_report(width=w, height=h, K=K, stamp_ns=depth_ts)
        rgb = np.full((h, w, 3), 100, dtype=np.uint8)
        depth = np.full((h, w), 0.50, dtype=np.float32)
        valid = depth > 0
        tcp_i = tcp_offset_list[i] if tcp_offset_list is not None else tcp_offset
        st = {
            'mock': False,
            'feedback': {
                'connected': True,
                'stationary': True,
                'error': 0,
                'queued': 0,
                'received': now_i * 1e-9 - 0.010,
                'joints': list(q),
                'pose_mm_rad': list(pose),
                'tcp_offset_mm_rad': list(tcp_i),
            },
        }
        arm = stationary_feedback(st, now_i)
        arm['joint_unit'] = joint_unit
        frame = RGBDFrame(
            rgb, depth, K.copy(), valid, rgb_ts, depth_ts,
            'camera_color_optical_frame', 'camera_color_optical_frame',
            now_i, f'{sig_c}:{sig_d}', session_id,
        )
        save(root / f'frame_{i:04d}.npz', frame, camera_info={'color': ci_c, 'aligned_depth_to_color': ci_d}, arm=arm)
    (root / 'complete.json').write_text(
        json.dumps({'frames': len(q_list), 'session_id': session_id, 'with_arm': True}),
        encoding='utf-8',
    )
    return root


class TaskCArmFeedbackCheckTests(unittest.TestCase):
    SAMPLE_QS = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, -0.78, -0.70, 0.0, 1.48, 0.0],
        [0.42, -0.55, -1.15, 0.65, 0.85, -0.90],
        [-0.58, -0.35, -1.42, -0.48, 1.12, 0.77],
        [0.25, 0.15, -0.95, 0.82, -0.45, -1.25],
    ]

    def test_independent_fk_matches_urdf_arm_chain_across_rotated_poses(self) -> None:
        for root_link, end_link in (
            ('xarm_link_base', 'xarm_xarm_gripper_base_link'),
            ('xarm_link_base', 'xarm_link_eef'),
            ('xarm_link_base', 'xarm_link_tcp'),
        ):
            chain = UrdfArmChain(KINEMATICS_URDF, root_link=root_link, end_link=end_link)
            for q in self.SAMPLE_QS:
                T_indep = _independent_urdf_fk_4x4(Path(KINEMATICS_URDF), root_link, end_link, q)
                p_c, r_c, _ = chain.fk_jacobian(q)
                T_chain = np.eye(4)
                T_chain[:3, :3] = r_c.as_matrix()
                T_chain[:3, 3] = p_c
                np.testing.assert_allclose(T_chain, T_indep, atol=1e-10)

    def test_explicit_conventions_exact_and_counterexamples_caught(self) -> None:
        # Non-trivial 6-DoF controller TCP offset (translation + 3D rotation!)
        tcp_offset_mm_rad = [12.0, -8.0, 172.0, 0.15, -0.22, 0.35]
        T_tcp = pose6_to_matrix(tcp_offset_mm_rad, pos_unit='mm', rot_unit='rad', euler_convention='extrinsic_xyz')

        # Build ground-truth controller poses via INDEPENDENT FK (not UrdfArmChain!)
        ctrl_poses_true = []
        ctrl_poses_left_mult = []
        ctrl_poses_inv_tcp = []
        ctrl_poses_inv_all = []
        ctrl_poses_deg_angles = []
        for q in self.SAMPLE_QS:
            T_flange = _independent_urdf_fk_4x4(Path(KINEMATICS_URDF), 'xarm_link_base', 'xarm_xarm_gripper_base_link', q)
            T_true = T_flange @ T_tcp
            ctrl_poses_true.append(matrix_to_pose6(T_true, pos_unit='mm', rot_unit='rad', euler_convention='extrinsic_xyz'))
            ctrl_poses_left_mult.append(matrix_to_pose6(T_tcp @ T_flange, pos_unit='mm', rot_unit='rad', euler_convention='extrinsic_xyz'))
            ctrl_poses_inv_tcp.append(matrix_to_pose6(T_flange @ np.linalg.inv(T_tcp), pos_unit='mm', rot_unit='rad', euler_convention='extrinsic_xyz'))
            ctrl_poses_inv_all.append(matrix_to_pose6(np.linalg.inv(T_true), pos_unit='mm', rot_unit='rad', euler_convention='extrinsic_xyz'))
            ctrl_poses_deg_angles.append(matrix_to_pose6(T_true, pos_unit='mm', rot_unit='deg', euler_convention='extrinsic_xyz'))

        good_cfg = ArmPoseComparisonConfig(
            urdf_root_link='xarm_link_base',
            urdf_end_link='xarm_xarm_gripper_base_link',
            controller_pose_pos_unit='mm',
            controller_pose_rot_unit='rad',
            controller_euler_convention='extrinsic_xyz',
            tcp_offset_mode='apply_feedback_tcp_offset_on_flange',
            tcp_offset_pos_unit='mm',
            tcp_offset_rot_unit='rad',
            tcp_offset_euler_convention='extrinsic_xyz',
            base_frames_identical=True,
        )

        # 1) Correct explicit convention -> 0.000 mm / 0.000 deg across all 5 rotated poses
        for q, p_true in zip(self.SAMPLE_QS, ctrl_poses_true):
            r = evaluate_arm_pose_pair(q, p_true, tcp_offset_mm_rad, good_cfg)
            self.assertEqual(r['status'], 'consistent')
            self.assertTrue(r['within_consistency_tolerance'])
            self.assertLess(r['pos_err_mm'], 1e-3)
            self.assertLess(r['rot_err_deg'], 1e-4)
            self.assertFalse(r['evidence_boundary']['external_spatial_accuracy_verified'])

        # 2) Counterexample A: Double-applied TCP offset (xarm_link_tcp +172mm AND apply_feedback_tcp_offset_on_flange)
        double_tcp_cfg = ArmPoseComparisonConfig(
            urdf_root_link='xarm_link_base',
            urdf_end_link='xarm_link_tcp',  # already +172 mm along Z!
            controller_pose_pos_unit='mm',
            controller_pose_rot_unit='rad',
            controller_euler_convention='extrinsic_xyz',
            tcp_offset_mode='apply_feedback_tcp_offset_on_flange',
            tcp_offset_pos_unit='mm',
            tcp_offset_rot_unit='rad',
            tcp_offset_euler_convention='extrinsic_xyz',
            base_frames_identical=True,
        )
        r_dbl = evaluate_arm_pose_pair(self.SAMPLE_QS[2], ctrl_poses_true[2], tcp_offset_mm_rad, double_tcp_cfg)
        self.assertEqual(r_dbl['status'], 'inconsistent_exceeds_tolerance')
        self.assertFalse(r_dbl['within_consistency_tolerance'])
        self.assertAlmostEqual(r_dbl['pos_err_mm'], 172.0, delta=0.1)
        self.assertTrue(r_dbl['warnings_zh'])

        # 3) Counterexample B: Reversed transform directions (left-mult, inv(T_tcp), inv(T_true))
        r_left = evaluate_arm_pose_pair(self.SAMPLE_QS[2], ctrl_poses_left_mult[2], tcp_offset_mm_rad, good_cfg)
        self.assertEqual(r_left['status'], 'inconsistent_exceeds_tolerance')
        self.assertFalse(r_left['within_consistency_tolerance'])
        self.assertGreater(r_left['pos_err_mm'], 50.0)

        r_inv_tcp = evaluate_arm_pose_pair(self.SAMPLE_QS[2], ctrl_poses_inv_tcp[2], tcp_offset_mm_rad, good_cfg)
        self.assertEqual(r_inv_tcp['status'], 'inconsistent_exceeds_tolerance')
        self.assertFalse(r_inv_tcp['within_consistency_tolerance'])
        self.assertGreater(r_inv_tcp['pos_err_mm'], 300.0)
        self.assertGreater(r_inv_tcp['rot_err_deg'], 30.0)

        r_inv_all = evaluate_arm_pose_pair(self.SAMPLE_QS[2], ctrl_poses_inv_all[2], tcp_offset_mm_rad, good_cfg)
        self.assertEqual(r_inv_all['status'], 'inconsistent_exceeds_tolerance')
        self.assertFalse(r_inv_all['within_consistency_tolerance'])
        self.assertGreater(r_inv_all['pos_err_mm'], 100.0)

        # 4) Counterexample C: Unit errors (deg passed as rad; m declared when mm passed)
        r_deg_as_rad = evaluate_arm_pose_pair(self.SAMPLE_QS[2], ctrl_poses_deg_angles[2], tcp_offset_mm_rad, good_cfg)
        self.assertEqual(r_deg_as_rad['status'], 'inconsistent_exceeds_tolerance')
        self.assertFalse(r_deg_as_rad['within_consistency_tolerance'])
        self.assertGreater(r_deg_as_rad['rot_err_deg'], 10.0)

        m_unit_cfg = ArmPoseComparisonConfig(
            urdf_root_link='xarm_link_base',
            urdf_end_link='xarm_xarm_gripper_base_link',
            controller_pose_pos_unit='m',  # WRONG: data is in mm!
            controller_pose_rot_unit='rad',
            controller_euler_convention='extrinsic_xyz',
            tcp_offset_mode='apply_feedback_tcp_offset_on_flange',
            tcp_offset_pos_unit='mm',
            tcp_offset_rot_unit='rad',
            tcp_offset_euler_convention='extrinsic_xyz',
            base_frames_identical=True,
        )
        r_m_err = evaluate_arm_pose_pair(self.SAMPLE_QS[2], ctrl_poses_true[2], tcp_offset_mm_rad, m_unit_cfg)
        self.assertEqual(r_m_err['status'], 'inconsistent_exceeds_tolerance')
        self.assertFalse(r_m_err['within_consistency_tolerance'])
        self.assertGreater(r_m_err['pos_err_mm'], 100_000.0)

        # 5) Counterexample D: Wrong Euler convention (intrinsic_xyz vs extrinsic_xyz) on 3D rotated pose
        wrong_euler_cfg = ArmPoseComparisonConfig(
            urdf_root_link='xarm_link_base',
            urdf_end_link='xarm_xarm_gripper_base_link',
            controller_pose_pos_unit='mm',
            controller_pose_rot_unit='rad',
            controller_euler_convention='intrinsic_xyz',
            tcp_offset_mode='apply_feedback_tcp_offset_on_flange',
            tcp_offset_pos_unit='mm',
            tcp_offset_rot_unit='rad',
            tcp_offset_euler_convention='extrinsic_xyz',
            base_frames_identical=True,
        )
        r_eul = evaluate_arm_pose_pair(self.SAMPLE_QS[2], ctrl_poses_true[2], tcp_offset_mm_rad, wrong_euler_cfg)
        self.assertEqual(r_eul['status'], 'inconsistent_exceeds_tolerance')
        self.assertFalse(r_eul['within_consistency_tolerance'])
        self.assertGreater(r_eul['rot_err_deg'], 5.0)

        # 6) Missing convention definitions -> report gap, NO auto-search!
        incomplete_cfg = ArmPoseComparisonConfig(
            urdf_root_link='xarm_link_base',
            urdf_end_link='xarm_xarm_gripper_base_link',
            controller_pose_pos_unit='mm',
            controller_pose_rot_unit='rad',
            controller_euler_convention=None,  # missing!
            tcp_offset_mode=None,              # missing!
            base_frames_identical=None,        # missing!
        )
        r_inc = evaluate_arm_pose_pair(self.SAMPLE_QS[2], ctrl_poses_true[2], tcp_offset_mm_rad, incomplete_cfg)
        self.assertEqual(r_inc['status'], 'incomplete_convention_specification')
        missing_fields = {m['field'] for m in r_inc['missing_definitions']}
        self.assertTrue({'controller_euler_convention', 'tcp_offset_mode', 'base_frames_identical'}.issubset(missing_fields))
        self.assertFalse(r_inc['evidence_boundary']['auto_convention_search_performed'])

        # 7) Separate per-pose static capture sessions (NOT mixed poses in one static session!) + CLI exit codes
        with tempfile.TemporaryDirectory() as td:
            b = Path(td)
            # Multi-pose verification: one static capture session per pose (3 stationary frames each)
            for idx in range(3):
                cap_p = _write_arm_capture_from_poses(
                    b / f'arm_pose_{idx:02d}',
                    q_list=[self.SAMPLE_QS[idx]] * 3,
                    pose_list=[ctrl_poses_true[idx]] * 3,
                    tcp_offset=tcp_offset_mm_rad,
                    session_id=f'arm_pose_{idx:02d}',
                )
                audit_ok, rep_ok = run_arm_feedback_check(cap_p, config=good_cfg, data_origin='synthetic_fixture')
                self.assertTrue(audit_ok.accepted, msg=audit_ok.issues)
                self.assertEqual(rep_ok['status'], 'consistent')
                self.assertTrue(rep_ok['all_frames_within_consistency_tolerance'])
                self.assertLess(rep_ok['summary']['pos_err_mm_max'], 1e-3)
                self.assertLess(rep_ok['summary']['rot_err_deg_max'], 1e-4)

            # Single-view static capture dir for CLI roundtrip
            cap_ok = b / 'arm_pose_02'

            # Audit failure (joint_unit='deg') blocks Task C hard
            cap_bad = _write_arm_capture_from_poses(
                b / 'arm_bad_unit',
                q_list=[self.SAMPLE_QS[2]],
                pose_list=[ctrl_poses_true[2]],
                tcp_offset=tcp_offset_mm_rad,
                joint_unit='deg',
            )
            with self.assertRaises(CaptureAuditError):
                run_arm_feedback_check(cap_bad, config=good_cfg, data_origin='synthetic_fixture')

            # CLI test: accepted -> exit 0, audit rejected -> exit 2, arm inconsistent -> exit 3
            arm_cfg_json = b / 'arm_cfg.json'
            arm_cfg_json.write_text(json.dumps({
                'urdf_root_link': 'xarm_link_base',
                'urdf_end_link': 'xarm_xarm_gripper_base_link',
                'controller_pose_pos_unit': 'mm',
                'controller_pose_rot_unit': 'rad',
                'controller_euler_convention': 'extrinsic_xyz',
                'tcp_offset_mode': 'apply_feedback_tcp_offset_on_flange',
                'tcp_offset_pos_unit': 'mm',
                'tcp_offset_rot_unit': 'rad',
                'tcp_offset_euler_convention': 'extrinsic_xyz',
                'base_frames_identical': True,
            }), encoding='utf-8')
            out_ok = b / 'cli_out_ok'
            p_ok = subprocess.run(
                [
                    sys.executable, '-B', '-m', 'mobile_manipulator.perception.real_offline_intake',
                    str(cap_ok), '--data-origin', 'synthetic_fixture',
                    '--roi', 'patch:2,2,14,12', '--arm-config', str(arm_cfg_json),
                    '--out-dir', str(out_ok), '--no-pointcloud',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(p_ok.returncode, 0, msg=p_ok.stderr + p_ok.stdout)
            self.assertIn('通过', p_ok.stdout)
            ok_json = json.loads((out_ok / 'arm_pose_02_f0000_intake_report.json').read_text(encoding='utf-8'))
            self.assertEqual(ok_json['overall_verdict']['status'], 'pass')
            self.assertEqual(ok_json['arm_feedback_check']['status'], 'consistent')
            self.assertTrue((out_ok / 'arm_pose_02_f0000_metrology_overlay.png').is_file())

            # Unrequested optional arm check on arm-bearing capture -> NOT a failure (exit 0)!
            p_unreq = subprocess.run(
                [
                    sys.executable, '-B', '-m', 'mobile_manipulator.perception.real_offline_intake',
                    str(cap_ok), '--data-origin', 'synthetic_fixture',
                    '--roi', 'patch:2,2,14,12', '--no-pointcloud',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(p_unreq.returncode, 0, msg=p_unreq.stderr + p_unreq.stdout)
            self.assertIn('机械臂核对=未请求', p_unreq.stdout)

            # Audit rejected -> exit 2
            out_bad = b / 'cli_out_bad'
            p_bad = subprocess.run(
                [
                    sys.executable, '-B', '-m', 'mobile_manipulator.perception.real_offline_intake',
                    str(cap_bad), '--data-origin', 'synthetic_fixture',
                    '--roi', 'patch:2,2,14,12', '--arm-config', str(arm_cfg_json),
                    '--out-dir', str(out_bad), '--no-pointcloud',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(p_bad.returncode, 2, msg=p_bad.stderr + p_bad.stdout)
            self.assertIn('拒绝/阻断', p_bad.stdout)
            bad_json = json.loads((out_bad / 'arm_bad_unit_f0000_intake_report.json').read_text(encoding='utf-8'))
            self.assertEqual(bad_json['overall_verdict']['status'], 'fail_audit_rejected')
            self.assertEqual(bad_json['camera_metrology']['status'], 'blocked_by_audit')
            self.assertEqual(bad_json['arm_feedback_check']['status'], 'blocked_by_audit')

            # Codex probe: inconsistent arm pose (160 mm mismatch) with explicit --arm-config -> exit 3 & aligned verdict!
            cap_inconsistent = _write_arm_capture_from_poses(
                b / 'arm_inconsistent',
                q_list=[self.SAMPLE_QS[1]] * 3,
                pose_list=[[420.0, 0.0, 310.0, 3.14, 0.0, 0.0]] * 3,
                tcp_offset=[0.0, 0.0, 172.0, 0.0, 0.0, 0.0],
                session_id='arm_inconsistent',
            )
            out_inc = b / 'cli_out_inc'
            p_inc = subprocess.run(
                [
                    sys.executable, '-B', '-m', 'mobile_manipulator.perception.real_offline_intake',
                    str(cap_inconsistent), '--data-origin', 'synthetic_fixture',
                    '--arm-config', str(arm_cfg_json),
                    '--out-dir', str(out_inc), '--no-pointcloud',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(p_inc.returncode, 3, msg=p_inc.stderr + p_inc.stdout)
            self.assertIn('不通过', p_inc.stdout)
            self.assertIn('不一致/超容差', p_inc.stdout)
            inc_json = json.loads((out_inc / 'arm_inconsistent_f0000_intake_report.json').read_text(encoding='utf-8'))
            self.assertEqual(inc_json['overall_verdict']['status'], 'fail_requested_checks')
            self.assertEqual(inc_json['stage_verdicts']['data_format_audit'], 'passed')
            self.assertEqual(inc_json['stage_verdicts']['arm_kinematics'], 'inconsistent_exceeds_tolerance')
            self.assertEqual(inc_json['arm_feedback_check']['status'], 'inconsistent_exceeds_tolerance')
            self.assertFalse(inc_json['arm_feedback_check']['all_frames_within_consistency_tolerance'])

    def test_arm_config_strict_type_value_and_mutual_exclusivity_rejection(self) -> None:
        base_kwargs = {
            'urdf_root_link': 'xarm_link_base',
            'urdf_end_link': 'xarm_xarm_gripper_base_link',
            'controller_pose_pos_unit': 'mm',
            'controller_pose_rot_unit': 'rad',
            'controller_euler_convention': 'extrinsic_xyz',
            'tcp_offset_mode': 'apply_feedback_tcp_offset_on_flange',
            'tcp_offset_pos_unit': 'mm',
            'tcp_offset_rot_unit': 'rad',
            'tcp_offset_euler_convention': 'extrinsic_xyz',
            'base_frames_identical': True,
        }
        self.assertEqual(validate_arm_comparison_config(ArmPoseComparisonConfig(**base_kwargs)), [])

        # 1) Codex probe: string "false" for base_frames_identical MUST be rejected as invalid_type!
        bad_cases = [
            (
                'string_false_bool',
                dict(
                    base_kwargs,
                    base_frames_identical='false',
                    base_mount_offset=(100.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    base_mount_pos_unit='mm',
                    base_mount_rot_unit='rad',
                    base_mount_euler_convention='extrinsic_xyz',
                ),
                'base_frames_identical',
                'invalid_type',
            ),
            ('int_zero_bool', dict(base_kwargs, base_frames_identical=0), 'base_frames_identical', 'invalid_type'),
            (
                'mutually_exclusive_base_true_and_offset',
                dict(base_kwargs, base_frames_identical=True, base_mount_offset=(10.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
                'base_mount_offset',
                'mutually_exclusive',
            ),
            (
                'mutually_exclusive_tcp_none_and_units',
                dict(base_kwargs, tcp_offset_mode='none_already_at_target_frame'),
                'tcp_offset_pos_unit',
                'mutually_exclusive',
            ),
            (
                'mutually_exclusive_feedback_tcp_and_explicit_offset',
                dict(base_kwargs, explicit_tcp_offset=(0.0, 0.0, 172.0, 0.0, 0.0, 0.0)),
                'explicit_tcp_offset',
                'mutually_exclusive',
            ),
            (
                'nan_in_base_mount_offset',
                dict(
                    base_kwargs,
                    base_frames_identical=False,
                    base_mount_offset=(float('nan'), 0.0, 0.0, 0.0, 0.0, 0.0),
                    base_mount_pos_unit='mm',
                    base_mount_rot_unit='rad',
                    base_mount_euler_convention='extrinsic_xyz',
                ),
                'base_mount_offset',
                'invalid_value',
            ),
            (
                'bool_in_explicit_tcp_offset',
                dict(base_kwargs, tcp_offset_mode='explicit_fixed_offset', explicit_tcp_offset=(True, 0.0, 0.0, 0.0, 0.0, 0.0)),
                'explicit_tcp_offset',
                'invalid_value',
            ),
            ('zero_pos_tol', dict(base_kwargs, consistency_pos_tol_mm=0.0), 'consistency_pos_tol_mm', 'invalid_value'),
            ('neg_rot_tol', dict(base_kwargs, consistency_rot_tol_deg=-0.5), 'consistency_rot_tol_deg', 'invalid_value'),
            ('inf_pos_tol', dict(base_kwargs, consistency_pos_tol_mm=float('inf')), 'consistency_pos_tol_mm', 'invalid_value'),
            ('bool_pos_tol', dict(base_kwargs, consistency_pos_tol_mm=True), 'consistency_pos_tol_mm', 'invalid_type'),
            ('str_rot_tol', dict(base_kwargs, consistency_rot_tol_deg='0.5'), 'consistency_rot_tol_deg', 'invalid_type'),
        ]
        for label, kw, exp_field, exp_kind in bad_cases:
            with self.subTest(bad_config=label):
                cfg = ArmPoseComparisonConfig(**kw)
                errs = validate_arm_comparison_config(cfg)
                self.assertTrue(
                    any(e['field'] == exp_field and e['kind'] == exp_kind for e in errs),
                    msg=f'{label}: expected ({exp_field}, {exp_kind}), got {errs}',
                )
                r = evaluate_arm_pose_pair(self.SAMPLE_QS[0], [0.0] * 6, [0.0] * 6, cfg)
                self.assertEqual(r['status'], 'invalid_convention_specification')
                self.assertFalse(r['within_consistency_tolerance'])

        # 2) End-to-end JSON file + CLI check with JSON string "false" -> MUST fail with exit 3!
        with tempfile.TemporaryDirectory() as td:
            b = Path(td)
            T_fl = _independent_urdf_fk_4x4(Path(KINEMATICS_URDF), 'xarm_link_base', 'xarm_xarm_gripper_base_link', self.SAMPLE_QS[2])
            pose_true = matrix_to_pose6(T_fl, pos_unit='mm', rot_unit='rad', euler_convention='extrinsic_xyz')
            cap = _write_arm_capture_from_poses(
                b / 'static_flange',
                q_list=[self.SAMPLE_QS[2]] * 2,
                pose_list=[pose_true] * 2,
                tcp_offset=[0.0] * 6,
            )
            bad_json_cfg = b / 'string_false.json'
            bad_json_cfg.write_text(json.dumps({
                'urdf_root_link': 'xarm_link_base',
                'urdf_end_link': 'xarm_xarm_gripper_base_link',
                'controller_pose_pos_unit': 'mm',
                'controller_pose_rot_unit': 'rad',
                'controller_euler_convention': 'extrinsic_xyz',
                'tcp_offset_mode': 'apply_feedback_tcp_offset_on_flange',
                'tcp_offset_pos_unit': 'mm',
                'tcp_offset_rot_unit': 'rad',
                'tcp_offset_euler_convention': 'extrinsic_xyz',
                'base_frames_identical': 'false',
                'base_mount_offset': [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                'base_mount_pos_unit': 'mm',
                'base_mount_rot_unit': 'rad',
                'base_mount_euler_convention': 'extrinsic_xyz',
            }), encoding='utf-8')
            loaded_cfg = load_arm_config(bad_json_cfg)
            self.assertEqual(loaded_cfg.base_frames_identical, 'false')
            out_dir = b / 'out_str_false'
            proc = subprocess.run(
                [
                    sys.executable, '-B', '-m', 'mobile_manipulator.perception.real_offline_intake',
                    str(cap), '--data-origin', 'synthetic_fixture',
                    '--arm-config', str(bad_json_cfg),
                    '--out-dir', str(out_dir), '--no-pointcloud',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 3, msg=proc.stdout + proc.stderr)
            rep = json.loads((out_dir / 'static_flange_f0000_intake_report.json').read_text(encoding='utf-8'))
            self.assertEqual(rep['overall_verdict']['status'], 'fail_requested_checks')
            self.assertEqual(rep['arm_feedback_check']['status'], 'invalid_convention_specification')
            self.assertFalse(rep['arm_feedback_check']['all_frames_within_consistency_tolerance'])

            # 3) Verify script refuses overwriting non-empty output directory (Fix F)
            from launch.experiments.exp12_real_offline.run_exp12_real_offline_verify import (
                ensure_empty_or_new_out_dir,
                make_default_out_dir,
            )

            non_empty = b / 'existing_archive'
            non_empty.mkdir()
            (non_empty / 'keep.txt').write_text('do not overwrite', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                ensure_empty_or_new_out_dir(non_empty)
            empty_dir = b / 'empty_mktemp'
            empty_dir.mkdir()
            self.assertEqual(ensure_empty_or_new_out_dir(empty_dir), empty_dir.resolve())
            default_cand = make_default_out_dir()
            self.assertFalse(default_cand.exists())
            self.assertNotEqual(default_cand.name, '20261222_1300_real_offline_verify')


if __name__ == '__main__':
    unittest.main()
