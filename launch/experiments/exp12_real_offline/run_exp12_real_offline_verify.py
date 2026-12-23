"""exp12_real_offline 全量离线验证与归档脚本（纯 CPU，零 Isaac / ROS / 硬件连接）。

覆盖范围：
- 任务 A：复现 Codex 四类反例（旧回放放行 vs 新严格验收拦截并阻断 B/C）、完整 camera.py 正例与 12 项单变量/中间帧突变、两组 50 帧旧 D435 实拍验收；
- 任务 B：四类合成对照（25° 倾斜平面、12.5% 空洞、3% +80 mm 离群点、+5% 尺度偏差“平面很平仍有尺度误差”）+ 两组旧实拍 ROI 量测与原图叠加 PNG；
- 任务 C：独立纯 NumPy URDF FK 复算对照、非零 6-DoF TCP 偏移与基座安装变换正例、TCP 重复应用 / 方向反转 / 单位错 / 欧拉角错 / 缺定义不自动猜测反例；
- 静态 AST 解耦审计与本轮独立 SHA256 证据清单生成（不触碰 exp11 既有清单与产物）。
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.kinematics.arm_feedback_check import (
    CARNAV_AND_URDF_CONTRACT_REFERENCE,
    ArmPoseComparisonConfig,
    evaluate_arm_pose_pair,
    matrix_to_pose6,
    pose6_to_matrix,
    run_arm_feedback_check,
)
from mobile_manipulator.kinematics.chain import UrdfArmChain
from mobile_manipulator.perception.camera_metrology import (
    LengthReferenceSpec,
    PlanarRoiSpec,
    run_camera_metrology,
)
from mobile_manipulator.perception.real_capture_audit import (
    CaptureAuditError,
    audit_real_capture_dir,
)
from mobile_manipulator.perception.real_offline_intake import (
    FIELD_FIRST_CAPTURE_CHECKLIST_ZH,
    load_metrology_config,
    run_real_offline_intake,
)
from mobile_manipulator.perception.real_replay import (
    inspect_real_capture_dir,
    require_real_observation_for_stage,
)
from mobile_manipulator.project_paths import KINEMATICS_URDF
from tests.integration.test_exp12_arm_feedback_check import (
    TaskCArmFeedbackCheckTests,
    _independent_urdf_fk_4x4,
    _write_arm_capture_from_poses,
)
from tests.perception.test_exp12_real_audit_and_metrology import (
    _tilted_plane_depth_map,
    _write_complete_nuc_capture,
)

CONFIG_DIR = Path(__file__).resolve().parent / 'configs'
EXP12_OUT_ROOT = ROOT / 'generated' / 'experiments' / 'exp12_real_offline'

FORBIDDEN_RUNTIME_MODS = frozenset({
    'rclpy', 'rospy', 'rosbag', 'sensor_msgs', 'std_msgs', 'geometry_msgs', 'message_filters',
    'isaaclab', 'isaacsim', 'omni', 'pxr', 'carb', 'torch', 'curobo', 'matplotlib', 'cv2',
})


def make_default_out_dir() -> Path:
    """默认按北京时间创建全新运行目录，绝不复用或覆盖历史归档目录。"""
    ts = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    cand = EXP12_OUT_ROOT / f'{ts}_real_offline_verify'
    suffix = 1
    while cand.exists():
        cand = EXP12_OUT_ROOT / f'{ts}_{suffix:02d}_real_offline_verify'
        suffix += 1
    return cand


def ensure_empty_or_new_out_dir(out_dir: Path) -> Path:
    """拒绝覆写任何已存在的非空实验输出目录（允许全新路径或 mktemp -d 创建的空目录）。"""
    resolved = out_dir.resolve()
    if resolved.exists():
        if not resolved.is_dir():
            raise FileExistsError(f'Output path exists and is not a directory: {resolved}')
        if any(resolved.iterdir()):
            raise FileExistsError(
                f'Refusing to overwrite existing non-empty output directory: {resolved}. '
                'Please specify a new/empty --out-dir or omit --out-dir to auto-create a fresh timestamped run directory.'
            )
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def _audit_new_modules_ast() -> dict[str, Any]:
    targets = [
        'mobile_manipulator/perception/real_capture_audit.py',
        'mobile_manipulator/perception/camera_metrology.py',
        'mobile_manipulator/kinematics/arm_feedback_check.py',
        'mobile_manipulator/perception/real_offline_intake.py',
    ]
    violations: list[dict[str, Any]] = []
    for rel in targets:
        p = ROOT / rel
        tree = ast.parse(p.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for m in mods:
                rm = m.split('.')[0]
                if rm in FORBIDDEN_RUNTIME_MODS or m.startswith('mobile_manipulator.evaluation'):
                    violations.append({'file': rel, 'line': node.lineno, 'target': m})
    return {'passed': len(violations) == 0, 'files_audited': targets, 'violations': violations}


def _run_task_a_summary(real_dirs: dict[str, Path]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        b = Path(td)
        # 1) Complete nuc_static_v1 positive controls (camera-only & with-arm)
        d_cam = _write_complete_nuc_capture(b / 'pos_cam_only', n_frames=3, with_arm=False)
        d_arm = _write_complete_nuc_capture(b / 'pos_with_arm', n_frames=5, with_arm=True)
        a_cam = audit_real_capture_dir(d_cam, data_origin='synthetic_fixture')
        a_arm = audit_real_capture_dir(d_arm, data_origin='synthetic_fixture')
        assert a_cam.accepted and a_arm.accepted

        # 2) Exact before/after reproduction of the 4 Codex counterexamples
        codex_four = [
            ('ce1_rgb_depth_61ms', lambda i, rt, dt, rv, cid, ci, arm: (rt, rt + 61_000_000 if i == 0 else dt, rv, cid, ci, arm), 'rgb_depth_sync_delta_exceeded'),
            ('ce2_declared_age_999ms', lambda i, rt, dt, rv, cid, ci, arm: (rt, dt, rv, cid, ci, dict(arm, feedback_age_at_pair_ms=999.0) if i == 0 else arm), 'arm_declared_vs_recomputed_age_mismatch'),
            ('ce3_joint_unit_deg', lambda i, rt, dt, rv, cid, ci, arm: (rt, dt, rv, cid, ci, dict(arm, joint_unit='deg') if i == 0 else arm), 'arm_joint_unit_mismatch'),
            ('ce4_color_info_width_432', lambda i, rt, dt, rv, cid, ci, arm: (rt, dt, rv, cid, {'color': dict(ci['color'], width=432), 'aligned_depth_to_color': ci['aligned_depth_to_color']} if i == 0 else ci, arm), 'camera_info_width_mismatch'),
        ]
        codex_results = []
        for name, mut, exp_code in codex_four:
            d = _write_complete_nuc_capture(b / name, n_frames=1, with_arm=True, mutate_fn=mut)
            old_ins, _, _, _ = inspect_real_capture_dir(d, source_label='synthetic_real_io_fixture')
            require_real_observation_for_stage(old_ins, 'stationary_arm_feedback_inspection')
            intake_new = run_real_offline_intake(
                d, data_origin='synthetic_fixture', roi_specs=[PlanarRoiSpec(name='r0', rect_uv=(2, 2, 10, 10))]
            )
            assert not intake_new['audit']['accepted']
            assert intake_new['camera_metrology']['status'] == 'blocked_by_audit'
            assert intake_new['arm_feedback_check']['status'] == 'blocked_by_audit'
            codes = [x['code'] for x in intake_new['audit']['issues']]
            assert exp_code in codes
            codex_results.append({
                'case': name,
                'old_real_replay_accepted': True,
                'old_reported_sync_ms': old_ins.inspected_sync_delta_ms,
                'old_reported_arm_age_ms': old_ins.arm_feedback_summary['inspected_feedback_age_ms'],
                'old_reported_joint_unit': old_ins.arm_feedback_summary['joint_unit'],
                'new_strict_audit_accepted': False,
                'new_downstream_b_status': intake_new['camera_metrology']['status'],
                'new_downstream_c_status': intake_new['arm_feedback_check']['status'],
                'new_issues': intake_new['audit']['issues'],
            })

        # 3) Middle-frame anomaly in 5-frame sequence
        d_mid = _write_complete_nuc_capture(
            b / 'mid_frame2_sync_45ms',
            n_frames=5,
            with_arm=True,
            mutate_fn=lambda i, rt, dt, rv, cid, ci, arm: (rt, rt + 45_000_000 if i == 2 else dt, rv, cid, ci, arm),
        )
        a_mid = audit_real_capture_dir(d_mid, data_origin='synthetic_fixture')
        assert not a_mid.accepted and any(x.frame_index == 2 and x.code == 'rgb_depth_sync_delta_exceeded' for x in a_mid.issues)

        # 4) Static-capture cross-frame arm jump & TCP change counterexamples (Codex Round 1 review)
        def _mid_q1_jump(i, rt, dt, rv, cid, ci, arm):
            if i == 1:
                fb = dict(arm['feedback'])
                fb['joints'] = [0.35, -0.78, -0.70, 0.0, 1.48, 0.0]
                fb['pose_mm_rad'] = [395.0, 145.0, 310.0, 3.14, 0.0, 0.35]
                arm = dict(arm, feedback=fb)
            return rt, dt, rv, cid, ci, arm

        d_qjump = _write_complete_nuc_capture(b / 'static_q1_jump_0p35rad', n_frames=3, with_arm=True, mutate_fn=_mid_q1_jump)
        a_qjump = audit_real_capture_dir(d_qjump, data_origin='synthetic_fixture')
        assert not a_qjump.accepted and any(x.code == 'arm_static_joints_changed_across_frames' for x in a_qjump.issues)

        def _mid_tcp_change(i, rt, dt, rv, cid, ci, arm):
            if i == 1:
                fb = dict(arm['feedback'])
                fb['tcp_offset_mm_rad'] = [0.0, 0.0, 150.0, 0.0, 0.0, 0.0]
                arm = dict(arm, feedback=fb)
            return rt, dt, rv, cid, ci, arm

        d_tcpchg = _write_complete_nuc_capture(b / 'static_tcp_change', n_frames=3, with_arm=True, mutate_fn=_mid_tcp_change)
        a_tcpchg = audit_real_capture_dir(d_tcpchg, data_origin='synthetic_fixture')
        assert not a_tcpchg.accepted and any(x.code == 'arm_tcp_offset_changed_across_frames' for x in a_tcpchg.issues)

    # 5) Historical real demos: accepted as historical_real_demo, REJECTED as field_new_capture!
    historical_audits = {}
    origin_mismatch_rejections = {}
    for tag, rdir in real_dirs.items():
        aud = audit_real_capture_dir(rdir, data_origin='historical_real_demo')
        assert aud.accepted and aud.record_format == 'legacy_demo_camera_only' and not aud.complete_json_verified
        historical_audits[tag] = aud.to_dict()

        aud_wrong_origin = audit_real_capture_dir(rdir, data_origin='field_new_capture')
        assert not aud_wrong_origin.accepted
        assert any(i.code == 'origin_format_incompatible' for i in aud_wrong_origin.issues)
        origin_mismatch_rejections[tag] = aud_wrong_origin.to_dict()

    return {
        'passed': True,
        'separated_by_origin': {
            'synthetic_fixture': {
                'positive_camera_only': a_cam.to_dict(),
                'positive_with_arm_5f': a_arm.to_dict(),
                'codex_four_counterexamples_before_vs_after': codex_results,
                'middle_frame2_sync_45ms': a_mid.to_dict(),
                'static_capture_q1_jump_0p35rad_rejected': a_qjump.to_dict(),
                'static_capture_tcp_change_rejected': a_tcpchg.to_dict(),
            },
            'historical_real_demo': historical_audits,
            'origin_format_mismatch_field_on_legacy_rejected': origin_mismatch_rejections,
            'field_new_capture': {'count': 0, 'status': 'untested_no_live_hardware_capture_yet'},
        },
    }


def _run_task_b_summary(real_dirs: dict[str, Path], out_dir: Path) -> dict[str, Any]:
    h, w = 240, 320
    K = np.array([[610.0, 0.0, 160.0], [0.0, 610.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    clean_z, _ = _tilted_plane_depth_map(h, w, K, tilt_x_deg=25.0, origin_perp_dist_m=0.50, scale_factor=1.0)
    p1_uv, p2_uv = (90, 70), (230, 170)

    def _pt(uv):
        u, v = uv
        z = float(clean_z[v, u])
        return np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], dtype=np.float64)

    true_len_m = float(np.linalg.norm(_pt(p2_uv) - _pt(p1_uv)))
    roi = PlanarRoiSpec(
        name='tilted_board_25deg',
        kind='rect',
        rect_uv=(60, 40, 260, 200),
        known_origin_to_plane_distance_m=0.50,
    )
    lref = LengthReferenceSpec(
        name='diag_chord',
        p1_uv=p1_uv,
        p2_uv=p2_uv,
        roi_name='tilted_board_25deg',
        patch_radius_px=0,
        known_length_m=true_len_m,
    )

    syn_results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        b = Path(td)
        # 1) Clean tilted 25 deg
        d_clean = _write_complete_nuc_capture(
            b / 'syn_clean_tilted', n_frames=3, with_arm=False, hw=(h, w),
            depth_fn=lambda i, hh, ww, kk: _tilted_plane_depth_map(hh, ww, kk, tilt_x_deg=25.0, origin_perp_dist_m=0.50, scale_factor=1.0)[0],
        )
        _, syn_results['clean_tilted_25deg'] = run_camera_metrology(
            d_clean, roi_specs=[roi], length_specs=[lref], data_origin='synthetic_fixture',
            overlay_out_path=out_dir / 'synthetic_tilted_25deg_metrology_overlay.png',
        )

        # 2) Depth holes (12.5%)
        def _hole_fn(i, hh, ww, kk):
            z, _ = _tilted_plane_depth_map(hh, ww, kk, tilt_x_deg=25.0, origin_perp_dist_m=0.50)
            z[100:150, 120:200] = 0.0
            return z

        d_holes = _write_complete_nuc_capture(b / 'syn_holes', n_frames=3, with_arm=False, hw=(h, w), depth_fn=_hole_fn)
        _, syn_results['tilted_with_12p5pct_holes'] = run_camera_metrology(
            d_holes, roi_specs=[roi], length_specs=[lref], data_origin='synthetic_fixture',
        )

        # 3) Outliers (3% +80 mm)
        rng = np.random.default_rng(20261222)
        sm = np.zeros((h, w), dtype=bool)
        us, vs = np.meshgrid(np.arange(60, 260), np.arange(40, 200))
        sel = rng.choice(us.size, size=int(0.03 * us.size), replace=False)
        sm[vs.ravel()[sel], us.ravel()[sel]] = True
        sm[p1_uv[1], p1_uv[0]] = False
        sm[p2_uv[1], p2_uv[0]] = False

        def _out_fn(i, hh, ww, kk):
            z, _ = _tilted_plane_depth_map(hh, ww, kk, tilt_x_deg=25.0, origin_perp_dist_m=0.50)
            z[sm] += 0.080
            return z

        d_out = _write_complete_nuc_capture(b / 'syn_outliers', n_frames=3, with_arm=False, hw=(h, w), depth_fn=_out_fn)
        _, syn_results['tilted_with_3pct_80mm_outliers'] = run_camera_metrology(
            d_out, roi_specs=[roi], length_specs=[lref], data_origin='synthetic_fixture',
            overlay_out_path=out_dir / 'synthetic_outliers_metrology_overlay.png',
        )

        # 4) +5% uniform depth scale bias (proves flat plane can still have scale error!)
        d_scale = _write_complete_nuc_capture(
            b / 'syn_scale_plus5pct', n_frames=3, with_arm=False, hw=(h, w),
            depth_fn=lambda i, hh, ww, kk: _tilted_plane_depth_map(hh, ww, kk, tilt_x_deg=25.0, origin_perp_dist_m=0.50, scale_factor=1.05)[0],
        )
        _, syn_results['tilted_with_plus5pct_scale_bias'] = run_camera_metrology(
            d_scale, roi_specs=[roi], length_specs=[lref], data_origin='synthetic_fixture',
        )

        # 5) Codex Round 2 degeneracy counterexamples: 1-row collinear ROI + 5x5 mixed foreground/background corner
        def _edge_fn(i, hh, ww, kk):
            z = np.full((hh, ww), 0.50, dtype=np.float32)
            z[6:11, 2:7] = 0.90
            z[8:11, 4:7] = 0.50
            return z

        d_edge = _write_complete_nuc_capture(b / 'syn_depth_edge', n_frames=2, with_arm=False, hw=(16, 20), depth_fn=_edge_fn)
        _, syn_results['codex_collinear_roi_rejected'] = run_camera_metrology(
            d_edge,
            roi_specs=[PlanarRoiSpec(name='line', kind='rect', rect_uv=(0, 4, 20, 5))],
            data_origin='synthetic_fixture',
        )
        assert syn_results['codex_collinear_roi_rejected']['status'] == 'unusable_or_ambiguous'
        assert syn_results['codex_collinear_roi_rejected']['rois']['line']['status'] == 'degenerate_roi_geometry'

        _, syn_results['codex_mixed_edge_r2_rejected'] = run_camera_metrology(
            d_edge,
            roi_specs=[PlanarRoiSpec(name='plane', kind='rect', rect_uv=(0, 0, 20, 5))],
            length_specs=[LengthReferenceSpec(
                name='edge_r2', p1_uv=(4, 8), p2_uv=(16, 8), roi_name=None,
                patch_radius_px=2, known_length_m=12.0 * 0.5 / 610.0,
            )],
            data_origin='synthetic_fixture',
        )
        assert syn_results['codex_mixed_edge_r2_rejected']['status'] == 'unusable_or_ambiguous'
        assert syn_results['codex_mixed_edge_r2_rejected']['length_references']['edge_r2']['status'] == 'ambiguous_endpoint_depth_discontinuity'

    # Real historical demos via unified intake CLI function
    real_intake: dict[str, Any] = {}
    cfg_map = {
        'abc_20261203_175952': CONFIG_DIR / 'metrology_175952.json',
        'abc_20261203_181103': CONFIG_DIR / 'metrology_181103.json',
    }
    for tag, rdir in real_dirs.items():
        rois, lengths = load_metrology_config(cfg_map[tag])
        rep = run_real_offline_intake(
            rdir,
            data_origin='historical_real_demo',
            frame_index=0,
            roi_specs=rois,
            length_specs=lengths,
            out_dir=out_dir / 'real_demos',
            stem=f'{tag}_f0000',
            export_pointcloud=True,
        )
        assert rep['overall_verdict']['status'] == 'pass', rep['overall_verdict']
        real_intake[tag] = rep

    # Real-data edge-discontinuity proof: Round 1 endpoint (368, 125) on 181103 touches 380->430 mm cube edge!
    _, real_edge_caught = run_camera_metrology(
        real_dirs['abc_20261203_181103'],
        roi_specs=[PlanarRoiSpec(name='blue_cube_top', kind='rect', rect_uv=(305, 95, 365, 155))],
        length_specs=[LengthReferenceSpec(
            name='round1_blue_edge_368', p1_uv=(302, 125), p2_uv=(368, 125),
            roi_name='blue_cube_top', patch_radius_px=2, known_length_m=None,
        )],
        data_origin='historical_real_demo',
    )
    assert real_edge_caught['status'] == 'unusable_or_ambiguous'
    assert real_edge_caught['length_references']['round1_blue_edge_368']['status'] == 'ambiguous_endpoint_depth_discontinuity'

    return {
        'passed': True,
        'synthetic_controls': syn_results,
        'historical_real_demo_intake': real_intake,
        'historical_real_demo_round1_edge_caught': real_edge_caught,
    }


def _run_task_c_summary() -> dict[str, Any]:
    qs = TaskCArmFeedbackCheckTests.SAMPLE_QS
    # 1) Independent URDF FK verification vs UrdfArmChain
    indep_max_pos_mm = 0.0
    indep_max_rot_deg = 0.0
    for root_link, end_link in (
        ('xarm_link_base', 'xarm_xarm_gripper_base_link'),
        ('xarm_link_base', 'xarm_link_eef'),
        ('xarm_link_base', 'xarm_link_tcp'),
    ):
        chain = UrdfArmChain(KINEMATICS_URDF, root_link=root_link, end_link=end_link)
        for q in qs:
            T_ind = _independent_urdf_fk_4x4(Path(KINEMATICS_URDF), root_link, end_link, q)
            p_c, r_c, _ = chain.fk_jacobian(q)
            T_c = np.eye(4)
            T_c[:3, :3] = r_c.as_matrix()
            T_c[:3, 3] = p_c
            dp_mm = float(np.linalg.norm(T_c[:3, 3] - T_ind[:3, 3]) * 1000.0)
            from scipy.spatial.transform import Rotation
            drot = math.degrees(float(Rotation.from_matrix(T_c[:3, :3].T @ T_ind[:3, :3]).magnitude()))
            indep_max_pos_mm = max(indep_max_pos_mm, dp_mm)
            indep_max_rot_deg = max(indep_max_rot_deg, drot)

    # 2) Multi-pose rotated synthetic poses with non-zero 6-DoF TCP offset + non-identity base mount test
    tcp6 = [12.0, -8.0, 172.0, 0.15, -0.22, 0.35]
    T_tcp = pose6_to_matrix(tcp6, pos_unit='mm', rot_unit='rad', euler_convention='extrinsic_xyz')
    ctrl_true = []
    for q in qs:
        T_fl = _independent_urdf_fk_4x4(Path(KINEMATICS_URDF), 'xarm_link_base', 'xarm_xarm_gripper_base_link', q)
        ctrl_true.append(matrix_to_pose6(T_fl @ T_tcp, pos_unit='mm', rot_unit='rad', euler_convention='extrinsic_xyz'))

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

    with tempfile.TemporaryDirectory() as td:
        b = Path(td)
        # Multi-pose FK verification: SEPARATE static capture session per pose (3 stationary frames each)!
        per_pose_sessions: list[dict[str, Any]] = []
        for idx, (q, p_true) in enumerate(zip(qs, ctrl_true)):
            d_pose = _write_arm_capture_from_poses(
                b / f'syn_arm_static_pose_{idx:02d}',
                q_list=[q] * 3,
                pose_list=[p_true] * 3,
                tcp_offset=tcp6,
                session_id=f'syn_arm_pose_{idx:02d}',
            )
            a_p, r_p = run_arm_feedback_check(d_pose, config=good_cfg, data_origin='synthetic_fixture')
            assert a_p.accepted and r_p['status'] == 'consistent' and r_p['all_frames_within_consistency_tolerance']
            per_pose_sessions.append({
                'pose_index': idx,
                'session_id': a_p.session_id,
                'status': r_p['status'],
                'summary': r_p['summary'],
            })

        # Non-identity base mount check (separate single-pose static sessions)
        base_off_mm_rad = [51.0, 0.0, 122.0, 0.0, 0.0, 0.30]
        T_base = pose6_to_matrix(base_off_mm_rad, pos_unit='mm', rot_unit='rad', euler_convention='extrinsic_xyz')
        mnt_cfg = ArmPoseComparisonConfig(
            urdf_root_link='xarm_link_base',
            urdf_end_link='xarm_xarm_gripper_base_link',
            controller_pose_pos_unit='mm',
            controller_pose_rot_unit='rad',
            controller_euler_convention='extrinsic_xyz',
            tcp_offset_mode='apply_feedback_tcp_offset_on_flange',
            tcp_offset_pos_unit='mm',
            tcp_offset_rot_unit='rad',
            tcp_offset_euler_convention='extrinsic_xyz',
            base_frames_identical=False,
            base_mount_offset=tuple(base_off_mm_rad),
            base_mount_pos_unit='mm',
            base_mount_rot_unit='rad',
            base_mount_euler_convention='extrinsic_xyz',
        )
        per_pose_mounted: list[dict[str, Any]] = []
        for idx, q in enumerate(qs[:3]):
            p_m = matrix_to_pose6(
                T_base @ _independent_urdf_fk_4x4(Path(KINEMATICS_URDF), 'xarm_link_base', 'xarm_xarm_gripper_base_link', q) @ T_tcp,
                pos_unit='mm', rot_unit='rad', euler_convention='extrinsic_xyz',
            )
            d_mnt = _write_arm_capture_from_poses(
                b / f'syn_arm_mounted_pose_{idx:02d}',
                q_list=[q] * 3,
                pose_list=[p_m] * 3,
                tcp_offset=tcp6,
                session_id=f'syn_arm_mounted_{idx:02d}',
            )
            a_m, r_m = run_arm_feedback_check(d_mnt, config=mnt_cfg, data_origin='synthetic_fixture')
            assert a_m.accepted and r_m['status'] == 'consistent'
            per_pose_mounted.append({'pose_index': idx, 'status': r_m['status'], 'summary': r_m['summary']})

        # Missing convention config check (single-pose static session)
        d_single = b / 'syn_arm_static_pose_02'
        _, missing_conv_res = run_arm_feedback_check(d_single, config=None, data_origin='synthetic_fixture')

        # Codex probe: JSON string "false" for base_frames_identical rejected as invalid_convention_specification (exit 3)
        str_false_cfg = ArmPoseComparisonConfig(
            urdf_root_link='xarm_link_base',
            urdf_end_link='xarm_xarm_gripper_base_link',
            controller_pose_pos_unit='mm',
            controller_pose_rot_unit='rad',
            controller_euler_convention='extrinsic_xyz',
            tcp_offset_mode='apply_feedback_tcp_offset_on_flange',
            tcp_offset_pos_unit='mm',
            tcp_offset_rot_unit='rad',
            tcp_offset_euler_convention='extrinsic_xyz',
            base_frames_identical='false',  # type: ignore[arg-type]
            base_mount_offset=(100.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            base_mount_pos_unit='mm',
            base_mount_rot_unit='rad',
            base_mount_euler_convention='extrinsic_xyz',
        )
        intake_str_false = run_real_offline_intake(
            d_single, data_origin='synthetic_fixture', arm_config=str_false_cfg, export_pointcloud=False
        )
        assert intake_str_false['overall_verdict']['status'] == 'fail_requested_checks'
        assert intake_str_false['overall_verdict']['recommended_exit_code'] == 3
        assert intake_str_false['arm_feedback_check']['status'] == 'invalid_convention_specification'

        # Codex probe: inconsistent arm pose (160 mm mismatch) -> status='inconsistent_exceeds_tolerance' & exit 3!
        d_inc = _write_arm_capture_from_poses(
            b / 'syn_arm_inconsistent_160mm',
            q_list=[qs[1]] * 3,
            pose_list=[[420.0, 0.0, 310.0, 3.14, 0.0, 0.0]] * 3,
            tcp_offset=[0.0, 0.0, 172.0, 0.0, 0.0, 0.0],
            session_id='syn_arm_inconsistent',
        )
        intake_inconsistent = run_real_offline_intake(
            d_inc, data_origin='synthetic_fixture', arm_config=good_cfg, export_pointcloud=False
        )
        assert intake_inconsistent['overall_verdict']['status'] == 'fail_requested_checks'
        assert intake_inconsistent['overall_verdict']['recommended_exit_code'] == 3
        assert intake_inconsistent['arm_feedback_check']['status'] == 'inconsistent_exceeds_tolerance'

    # Injected counterexamples on rotated pose qs[2]
    q_ref = qs[2]
    T_fl_ref = _independent_urdf_fk_4x4(Path(KINEMATICS_URDF), 'xarm_link_base', 'xarm_xarm_gripper_base_link', q_ref)
    T_true_ref = T_fl_ref @ T_tcp
    ce_double_tcp = evaluate_arm_pose_pair(
        q_ref, ctrl_true[2], tcp6,
        ArmPoseComparisonConfig(
            urdf_root_link='xarm_link_base', urdf_end_link='xarm_link_tcp',
            controller_pose_pos_unit='mm', controller_pose_rot_unit='rad', controller_euler_convention='extrinsic_xyz',
            tcp_offset_mode='apply_feedback_tcp_offset_on_flange',
            tcp_offset_pos_unit='mm', tcp_offset_rot_unit='rad', tcp_offset_euler_convention='extrinsic_xyz',
            base_frames_identical=True,
        ),
    )
    ce_left_mult = evaluate_arm_pose_pair(
        q_ref, matrix_to_pose6(T_tcp @ T_fl_ref, pos_unit='mm', rot_unit='rad', euler_convention='extrinsic_xyz'), tcp6, good_cfg
    )
    ce_inv_tcp = evaluate_arm_pose_pair(
        q_ref, matrix_to_pose6(T_fl_ref @ np.linalg.inv(T_tcp), pos_unit='mm', rot_unit='rad', euler_convention='extrinsic_xyz'), tcp6, good_cfg
    )
    ce_inv_pose = evaluate_arm_pose_pair(
        q_ref, matrix_to_pose6(np.linalg.inv(T_true_ref), pos_unit='mm', rot_unit='rad', euler_convention='extrinsic_xyz'), tcp6, good_cfg
    )
    ce_deg_as_rad = evaluate_arm_pose_pair(
        q_ref, matrix_to_pose6(T_true_ref, pos_unit='mm', rot_unit='deg', euler_convention='extrinsic_xyz'), tcp6, good_cfg
    )
    ce_m_vs_mm = evaluate_arm_pose_pair(
        q_ref, ctrl_true[2], tcp6,
        ArmPoseComparisonConfig(
            urdf_root_link='xarm_link_base', urdf_end_link='xarm_xarm_gripper_base_link',
            controller_pose_pos_unit='m', controller_pose_rot_unit='rad', controller_euler_convention='extrinsic_xyz',
            tcp_offset_mode='apply_feedback_tcp_offset_on_flange',
            tcp_offset_pos_unit='mm', tcp_offset_rot_unit='rad', tcp_offset_euler_convention='extrinsic_xyz',
            base_frames_identical=True,
        ),
    )
    ce_wrong_euler = evaluate_arm_pose_pair(
        q_ref, ctrl_true[2], tcp6,
        ArmPoseComparisonConfig(
            urdf_root_link='xarm_link_base', urdf_end_link='xarm_xarm_gripper_base_link',
            controller_pose_pos_unit='mm', controller_pose_rot_unit='rad', controller_euler_convention='intrinsic_xyz',
            tcp_offset_mode='apply_feedback_tcp_offset_on_flange',
            tcp_offset_pos_unit='mm', tcp_offset_rot_unit='rad', tcp_offset_euler_convention='extrinsic_xyz',
            base_frames_identical=True,
        ),
    )

    assert missing_conv_res['status'] == 'incomplete_convention_specification'
    for ce in (ce_double_tcp, ce_left_mult, ce_inv_tcp, ce_inv_pose, ce_deg_as_rad, ce_m_vs_mm, ce_wrong_euler):
        assert ce['status'] == 'inconsistent_exceeds_tolerance'
        assert not ce['within_consistency_tolerance']

    return {
        'passed': True,
        'carnav_and_urdf_contract_reference': CARNAV_AND_URDF_CONTRACT_REFERENCE,
        'independent_urdf_fk_max_pos_err_mm': round(indep_max_pos_mm, 10),
        'independent_urdf_fk_max_rot_err_deg': round(indep_max_rot_deg, 10),
        'synthetic_positive_5_separate_pose_sessions': per_pose_sessions,
        'synthetic_positive_3_separate_mounted_pose_sessions': per_pose_mounted,
        'missing_convention_gap_report': missing_conv_res,
        'codex_string_false_config_rejected': {
            'overall_verdict': intake_str_false['overall_verdict'],
            'arm_status': intake_str_false['arm_feedback_check']['status'],
            'validation_errors': intake_str_false['arm_feedback_check']['validation_errors'],
        },
        'codex_inconsistent_160mm_verdict_aligned': {
            'overall_verdict': intake_inconsistent['overall_verdict'],
            'stage_verdicts': intake_inconsistent['stage_verdicts'],
            'arm_status': intake_inconsistent['arm_feedback_check']['status'],
            'pos_err_mm_max': intake_inconsistent['arm_feedback_check']['summary']['pos_err_mm_max'],
        },
        'injected_counterexamples': {
            'double_applied_tcp_offset': ce_double_tcp,
            'left_multiplied_tcp_order': ce_left_mult,
            'inverted_tcp_offset': ce_inv_tcp,
            'inverted_controller_pose': ce_inv_pose,
            'deg_passed_as_rad': ce_deg_as_rad,
            'm_declared_for_mm_data': ce_m_vs_mm,
            'wrong_euler_intrinsic_vs_extrinsic': ce_wrong_euler,
        },
        'real_arm_capture_status': 'untested_no_live_arm_capture_yet',
    }


def _write_run_manifest(out_dir: Path) -> Path:
    """仅校验本轮 exp12 冻结源码、配置、测试与产物快照，不触碰根文档或公共索引。"""
    pinned_rel = [
        'mobile_manipulator/perception/real_capture_audit.py',
        'mobile_manipulator/perception/camera_metrology.py',
        'mobile_manipulator/kinematics/arm_feedback_check.py',
        'mobile_manipulator/perception/real_offline_intake.py',
        'tests/perception/test_exp12_real_audit_and_metrology.py',
        'tests/integration/test_exp12_arm_feedback_check.py',
        'launch/experiments/exp12_real_offline/run_exp12_real_offline_verify.py',
        'launch/experiments/exp12_real_offline/configs/metrology_175952.json',
        'launch/experiments/exp12_real_offline/configs/metrology_181103.json',
        'launch/experiments/exp12_real_offline/configs/arm_convention_carnav_flange_plus_tcp.json',
    ]
    lines: list[str] = []
    for rel in pinned_rel:
        p = ROOT / rel
        assert p.is_file(), f'Missing {rel}'
        lines.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}')
    for f in sorted(out_dir.rglob('*')):
        if f.is_file() and f.name != 'manifest.sha256' and f.name != 'plotly.min.js':
            rel = str(f.relative_to(ROOT))
            lines.append(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {rel}')
    manifest_path = out_dir / 'manifest.sha256'
    manifest_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return manifest_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--real-capture-175952', type=Path, required=True)
    ap.add_argument('--real-capture-181103', type=Path, required=True)
    ap.add_argument(
        '--out-dir',
        type=Path,
        default=None,
        help='全新或空输出目录；省略时自动在 generated/experiments/exp12_real_offline/ 下按北京时间新建时间戳目录，禁止覆盖已有非空目录。',
    )
    args = ap.parse_args()

    out_dir = ensure_empty_or_new_out_dir(args.out_dir if args.out_dir is not None else make_default_out_dir())
    real_dirs = {
        'abc_20261203_175952': args.real_capture_175952.resolve(),
        'abc_20261203_181103': args.real_capture_181103.resolve(),
    }

    ast_audit = _audit_new_modules_ast()
    assert ast_audit['passed'], f'AST decoupling violation: {ast_audit}'
    task_a = _run_task_a_summary(real_dirs)
    task_b = _run_task_b_summary(real_dirs, out_dir)
    task_c = _run_task_c_summary()

    summary = {
        'exp_id': 'exp12_real_offline',
        'python': sys.executable,
        'ast_decoupling_audit': ast_audit,
        'task_a_strict_audit': task_a,
        'task_b_camera_metrology': task_b,
        'task_c_arm_feedback_check': task_c,
        'field_first_capture_checklist_zh': FIELD_FIRST_CAPTURE_CHECKLIST_ZH,
    }
    _dump_json(out_dir / 'exp12_full_verification_summary.json', summary)
    mpath = _write_run_manifest(out_dir)
    print(f'[exp12_real_offline] ALL A+B+C CHECKS PASSED -> {out_dir}')
    print(f'[exp12_real_offline] Manifest written -> {mpath}')


if __name__ == '__main__':
    main()
