"""exp12_real_offline 第三轮勘误与补强验证：量测输入请求严格校验 + 历史录像与原反例全回归。

验证范围（纯 CPU 离线，不连真机、不启 Isaac、不制定未经实测支持的硬件精度阈值）：
1. 复现并验证 Codex 发现的全部 6+ 类量测请求反例（JSON 同名 ROI、CLI 同名 ROI、JSON+CLI 混用同名 ROI、
   同名参照线段、同像素双端 p1_uv==p2_uv、显式空配置 {} 与 {"rois": []}、未知 roi_name 引用、
   仅传线段无 ROI）：均返回退出码 3、structured JSON `camera_metrology.status='invalid_metrology_request'`、
   明确出错字段及一致的中文摘要，绝不静默覆盖、静默跳过或抛出未捕获异常；
2. 验证所有既有约束保持不变：未请求可选项退出 0、任务 A 拒收（来源错配 / 61 ms 异步 / 跨帧换姿，即便同传非法量测）
   仍硬阻断退出 2、共线 ROI / 混深边缘（含真值诱饵不被用来反修测量）/ 机械臂字符串 "false" 与超差退出 3；
3. 使用两组历史真实 D435 录像（175952、181103，各 50 帧）与既有量测配置复验。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.perception.real_capture_audit import build_complete_camera_info_report
from mobile_manipulator.real_io.frame import RGBDFrame
from mobile_manipulator.real_io.records import save, stationary_feedback

DEMO_175952 = ROOT.parent / 'curobo_mapping_demo/outputs/abc_20261203_175952/capture/frames'
DEMO_181103 = ROOT.parent / 'curobo_mapping_demo/outputs/abc_20261203_181103/capture/frames'
CFG_175952 = ROOT / 'launch/experiments/exp12_real_offline/configs/metrology_175952.json'
CFG_181103 = ROOT / 'launch/experiments/exp12_real_offline/configs/metrology_181103.json'


def _make_synthetic_step_scene(out_dir: Path, *, skew_ms: float = 1.5, q_jump_rad: float = 0.0) -> Path:
    """构建 20x16 合成阶跃场景（v<9 前景 z=0.5 m，v>=9 背景 z=0.9 m），严格符合 nuc_static_v1 完整格式。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = 16, 20
    K = np.array([[610.0, 0.0, w / 2.0], [0.0, 610.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    depth_m = np.full((h, w), 0.50, dtype=np.float32)
    depth_m[6:11, 2:7] = 0.90
    depth_m[8:11, 4:7] = 0.50
    valid = np.ones((h, w), dtype=bool)
    base_now = time.monotonic_ns()
    base_ts = 1_700_000_000_000_000_000
    skew_ns = int(round(skew_ms * 1e6))

    for idx in range(3):
        now_i = base_now + idx * 50_000_000
        rgb_ts = base_ts + idx * 100_000_000
        depth_ts = rgb_ts + skew_ns
        ci_c, sig_c = build_complete_camera_info_report(width=w, height=h, K=K, stamp_ns=rgb_ts)
        ci_d, sig_d = build_complete_camera_info_report(width=w, height=h, K=K, stamp_ns=depth_ts)
        calib_id = f'{sig_c}:{sig_d}'
        q_rad = [0.0, -0.78, -0.70, 0.0, 1.48, 0.0]
        if idx == 2 and q_jump_rad != 0.0:
            q_rad[0] += q_jump_rad
        st = {
            'mock': False,
            'feedback': {
                'connected': True,
                'stationary': True,
                'error': 0,
                'queued': 0,
                'received': now_i * 1e-9 - 0.012,
                'joints': q_rad,
                'pose_mm_rad': [420.0, 0.0, 310.0, 3.14, 0.0, 0.0],
                'tcp_offset_mm_rad': [0.0, 0.0, 172.0, 0.0, 0.0, 0.0],
            },
        }
        arm = stationary_feedback(st, now_i)
        frame = RGBDFrame(
            rgb=np.ascontiguousarray(rgb),
            depth_m=np.ascontiguousarray(depth_m),
            intrinsics=np.ascontiguousarray(K.copy()),
            valid_depth_mask=valid,
            rgb_stamp_ns=rgb_ts,
            depth_stamp_ns=depth_ts,
            rgb_frame_id='camera_color_optical_frame',
            depth_frame_id='camera_color_optical_frame',
            received_monotonic_ns=now_i,
            calibration_id=calib_id,
            session_id=out_dir.name,
        )
        save(
            out_dir / f'frame_{idx:04d}.npz',
            frame,
            camera_info={'color': ci_c, 'aligned_depth_to_color': ci_d},
            arm=arm,
        )
    (out_dir / 'complete.json').write_text(
        json.dumps({'frames': 3, 'session_id': out_dir.name, 'with_arm': True}),
        encoding='utf-8',
    )
    return out_dir


def _run_cli(args: list[str]) -> tuple[int, dict[str, Any] | None, str, str]:
    proc = subprocess.run(
        [sys.executable, '-B', '-m', 'mobile_manipulator.perception.real_offline_intake', *args, '--json-stdout', '--no-pointcloud'],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    parsed = None
    if proc.stdout.strip():
        parsed = json.loads(proc.stdout)
    return proc.returncode, parsed, proc.stdout, proc.stderr


def run_all_checks(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path = out_dir / 'exp12_round3_metrology_errata_report.json'
    if summary_json_path.exists():
        raise FileExistsError(f'Refusing to overwrite existing exp12 Round 3 report: {summary_json_path}')

    counterexample_rows: list[dict[str, Any]] = []
    regression_rows: list[dict[str, Any]] = []
    historical_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix='exp12_r3_verify_') as td:
        tdir = Path(td)
        clean_cap = _make_synthetic_step_scene(tdir / 'clean_step')
        skew_cap = _make_synthetic_step_scene(tdir / 'skew_61ms', skew_ms=61.0)
        qjump_cap = _make_synthetic_step_scene(tdir / 'q_jump', q_jump_rad=0.25)

        def _write_cfg(name: str, obj: dict[str, Any]) -> Path:
            p = tdir / name
            p.write_text(json.dumps(obj, indent=2), encoding='utf-8')
            return p

        # --- Part 1: 8 Counterexample Cases (covering all 6 Codex metrology bugs + combinations) ---
        c_specs = [
            (
                'CE1_dup_roi_in_json',
                'JSON 配置内重名 ROI（先退化单行后有效平面，旧实现会静默覆写）',
                [
                    str(clean_cap), '--data-origin', 'synthetic_fixture',
                    '--metrology-config', str(_write_cfg('ce1.json', {
                        'rois': [
                            {'name': 'line', 'rect_uv': [0, 4, 20, 5]},
                            {'name': 'line', 'rect_uv': [0, 0, 20, 5]},
                        ],
                    })),
                ],
                3, 'invalid_metrology_request', 'duplicate_roi_name',
            ),
            (
                'CE2_dup_roi_in_cli',
                '命令行 --roi 重名（先退化单行后有效平面，旧实现返回 exit=0 pass）',
                [
                    str(clean_cap), '--data-origin', 'synthetic_fixture',
                    '--roi', 'line:0,4,20,5', '--roi', 'line:0,0,20,5',
                ],
                3, 'invalid_metrology_request', 'duplicate_roi_name',
            ),
            (
                'CE3_dup_roi_json_plus_cli_mixed',
                'JSON 与命令行 --roi 混用重名（Codex 原反例：旧实现返回 exit=0 pass）',
                [
                    str(clean_cap), '--data-origin', 'synthetic_fixture',
                    '--metrology-config', str(_write_cfg('ce3.json', {
                        'rois': [{'name': 'line', 'rect_uv': [0, 4, 20, 5]}],
                    })),
                    '--roi', 'line:0,0,20,5',
                ],
                3, 'invalid_metrology_request', 'duplicate_roi_name',
            ),
            (
                'CE4_dup_length_name',
                '重复参照线段名称（旧实现后一条静默覆盖前一条）',
                [
                    str(clean_cap), '--data-origin', 'synthetic_fixture',
                    '--metrology-config', str(_write_cfg('ce4.json', {
                        'rois': [{'name': 'flat', 'rect_uv': [0, 0, 20, 5]}],
                        'length_references': [
                            {'name': 'seg', 'p1_uv': [2, 2], 'p2_uv': [16, 2], 'roi_name': 'flat'},
                            {'name': 'seg', 'p1_uv': [4, 3], 'p2_uv': [14, 3], 'roi_name': 'flat'},
                        ],
                    })),
                ],
                3, 'invalid_metrology_request', 'duplicate_length_name',
            ),
            (
                'CE5_same_pixel_endpoints',
                '参照线段 p1_uv == p2_uv（旧实现产出 0.0 mm 且返回 exit=0 pass）',
                [
                    str(clean_cap), '--data-origin', 'synthetic_fixture',
                    '--metrology-config', str(_write_cfg('ce5.json', {
                        'rois': [{'name': 'flat', 'rect_uv': [0, 0, 20, 5]}],
                        'length_references': [
                            {'name': 'same', 'p1_uv': [12, 8], 'p2_uv': [12, 8], 'known_length_m': 0.1},
                        ],
                    })),
                ],
                3, 'invalid_metrology_request', 'identical_endpoints',
            ),
            (
                'CE6a_explicit_empty_config_dict',
                '显式传入空量测配置 {}（旧实现误判 not_requested 并返回 exit=0 pass）',
                [
                    str(clean_cap), '--data-origin', 'synthetic_fixture',
                    '--metrology-config', str(_write_cfg('ce6a.json', {})),
                ],
                3, 'invalid_metrology_request', 'empty_metrology_request',
            ),
            (
                'CE6b_explicit_empty_rois_list',
                '显式传入 {"rois": []}（旧实现误判 not_requested 并返回 exit=0 pass）',
                [
                    str(clean_cap), '--data-origin', 'synthetic_fixture',
                    '--metrology-config', str(_write_cfg('ce6b.json', {'rois': [], 'length_references': []})),
                ],
                3, 'invalid_metrology_request', 'empty_metrology_request',
            ),
            (
                'CE7_unknown_roi_name_ref',
                '线段引用不存在的 roi_name（旧实现抛未捕获 ValueError）',
                [
                    str(clean_cap), '--data-origin', 'synthetic_fixture',
                    '--metrology-config', str(_write_cfg('ce7.json', {
                        'rois': [{'name': 'flat', 'rect_uv': [0, 0, 20, 5]}],
                        'length_references': [
                            {'name': 'seg_bad_ref', 'p1_uv': [2, 2], 'p2_uv': [16, 2], 'roi_name': 'missing_roi'},
                        ],
                    })),
                ],
                3, 'invalid_metrology_request', 'unknown_roi_reference',
            ),
            (
                'CE8_length_without_roi',
                '仅传 length_references 而无 ROI（旧实现在任务 A 之前抛未捕获 ValueError）',
                [
                    str(clean_cap), '--data-origin', 'synthetic_fixture',
                    '--metrology-config', str(_write_cfg('ce8.json', {
                        'length_references': [
                            {'name': 'orphan_seg', 'p1_uv': [2, 2], 'p2_uv': [16, 2]},
                        ],
                    })),
                ],
                3, 'invalid_metrology_request', 'missing_required_roi',
            ),
        ]

        for cid, desc, cli_args, exp_rc, exp_met_st, exp_err_kind in c_specs:
            rc, payload, _, stderr = _run_cli(cli_args)
            assert payload is not None, f'{cid}: empty JSON stdout; stderr={stderr}'
            assert rc == exp_rc, f'{cid}: expected rc={exp_rc}, got {rc}'
            ov = payload['overall_verdict']
            sv = payload['stage_verdicts']
            cm = payload['camera_metrology']
            kinds = [e['kind'] for e in cm.get('validation_errors', [])]
            fields = [e['field'] for e in cm.get('validation_errors', [])]
            assert ov['recommended_exit_code'] == exp_rc
            assert ov['status'] == 'fail_requested_checks'
            assert sv['camera_metrology'] == exp_met_st
            assert cm['status'] == exp_met_st
            assert exp_err_kind in kinds, f'{cid}: expected {exp_err_kind} in {kinds}'
            assert 'invalid_metrology_request' in payload['summary_zh']
            counterexample_rows.append({
                'case_id': cid,
                'description_zh': desc,
                'exit_code': rc,
                'overall_status': ov['status'],
                'stage_camera_metrology': sv['camera_metrology'],
                'camera_metrology_status': cm['status'],
                'error_kinds': kinds,
                'error_fields': fields,
                'summary_consistent': ('invalid_metrology_request' in payload['summary_zh'] and f'exit={rc}' in payload['summary_zh']),
                'passed': True,
            })

        # --- Part 2: Preserved Core Regressions (exit 0 / exit 2 / exit 3) ---
        # R1: Truly unrequested optional checks -> exit 0
        rc, p, _, _ = _run_cli([str(clean_cap), '--data-origin', 'synthetic_fixture'])
        assert rc == 0 and p['overall_verdict']['status'] == 'pass' and p['camera_metrology']['status'] == 'not_requested'
        regression_rows.append({'case_id': 'R1_truly_unrequested_exit0', 'exit_code': rc, 'overall_status': p['overall_verdict']['status'], 'camera_metrology_status': p['camera_metrology']['status'], 'passed': True})

        # R2: 61 ms sync skew + orphan length config -> Task A MUST block FIRST with exit 2 (not uncaught ValueError!)
        rc, p, _, _ = _run_cli([
            str(skew_cap), '--data-origin', 'synthetic_fixture',
            '--metrology-config', str(tdir / 'ce8.json'),
        ])
        assert rc == 2 and p['overall_verdict']['status'] == 'fail_audit_rejected' and p['camera_metrology']['status'] == 'blocked_by_audit'
        regression_rows.append({'case_id': 'R2_61ms_skew_blocks_before_metrology_exit2', 'exit_code': rc, 'overall_status': p['overall_verdict']['status'], 'camera_metrology_status': p['camera_metrology']['status'], 'passed': True})

        # R3: Mid-session arm q jump -> exit 2
        rc, p, _, _ = _run_cli([str(qjump_cap), '--data-origin', 'synthetic_fixture'])
        assert rc == 2 and p['overall_verdict']['status'] == 'fail_audit_rejected'
        regression_rows.append({'case_id': 'R3_mid_session_q_jump_exit2', 'exit_code': rc, 'overall_status': p['overall_verdict']['status'], 'passed': True})

        # R4: Collinear ROI + mixed-depth foreground/background edge with truth decoy (known_length_m NOT used to alter measurement!)
        rc, p, _, _ = _run_cli([
            str(clean_cap), '--data-origin', 'synthetic_fixture',
            '--metrology-config', str(_write_cfg('r4_mixed.json', {
                'rois': [
                    {'name': 'line', 'rect_uv': [0, 4, 20, 5]},
                    {'name': 'plane', 'rect_uv': [0, 0, 20, 5]},
                ],
                'length_references': [
                    {'name': 'mixed_edge', 'p1_uv': [4, 8], 'p2_uv': [16, 8], 'patch_radius_px': 2, 'known_length_m': 0.5 * 12.0 / 610.0},
                ],
            })),
        ])
        assert rc == 3 and p['camera_metrology']['status'] == 'unusable_or_ambiguous'
        assert p['camera_metrology']['rois']['line']['status'] == 'degenerate_roi_geometry'
        assert p['camera_metrology']['rois']['plane']['status'] == 'ok'
        me = p['camera_metrology']['length_references']['mixed_edge']
        assert me['status'] == 'ambiguous_endpoint_depth_discontinuity'
        assert me['scale_error_status'] == 'unreliable_ambiguous_endpoint_reselect'
        assert me['raw_measured_3d_length_mm'] > 300.0  # truth decoy (9.84 mm) did NOT bias raw 3D measurement (~400 mm)!
        # R4b: Change known_length_m truth decoy from 9.84 mm to 400.0 mm -> raw measurement & rejection MUST stay IDENTICAL!
        rc_b, p_b, _, _ = _run_cli([
            str(clean_cap), '--data-origin', 'synthetic_fixture',
            '--metrology-config', str(_write_cfg('r4b_mixed_decoy2.json', {
                'rois': [
                    {'name': 'line', 'rect_uv': [0, 4, 20, 5]},
                    {'name': 'plane', 'rect_uv': [0, 0, 20, 5]},
                ],
                'length_references': [
                    {'name': 'mixed_edge', 'p1_uv': [4, 8], 'p2_uv': [16, 8], 'patch_radius_px': 2, 'known_length_m': 0.400},
                ],
            })),
        ])
        me_b = p_b['camera_metrology']['length_references']['mixed_edge']
        assert rc_b == 3 and me_b['status'] == me['status']
        assert me_b['raw_measured_3d_length_mm'] == me['raw_measured_3d_length_mm']
        regression_rows.append({
            'case_id': 'R4_collinear_and_mixed_depth_truth_decoy_exit3',
            'exit_code': rc,
            'line_status': p['camera_metrology']['rois']['line']['status'],
            'mixed_edge_status': me['status'],
            'raw_measured_3d_length_mm': me['raw_measured_3d_length_mm'],
            'known_length_decoy1_mm': me['known_length_mm'],
            'known_length_decoy2_mm': me_b['known_length_mm'],
            'decoy_independent_identical_raw_and_status': True,
            'passed': True,
        })

        # R5: Arm config JSON "false" string -> invalid_convention_specification exit 3
        base_arm = json.loads((ROOT / 'launch/experiments/exp12_real_offline/configs/arm_convention_carnav_flange_plus_tcp.json').read_text(encoding='utf-8'))
        arm_str_false = _write_cfg('arm_str_false.json', dict(
            base_arm,
            base_frames_identical='false',
            base_mount_offset=[100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            base_mount_pos_unit='mm',
            base_mount_rot_unit='rad',
            base_mount_euler_convention='extrinsic_xyz',
        ))
        rc, p, _, _ = _run_cli([str(clean_cap), '--data-origin', 'synthetic_fixture', '--arm-config', str(arm_str_false)])
        assert rc == 3 and p['arm_feedback_check']['status'] == 'invalid_convention_specification'
        regression_rows.append({'case_id': 'R5_arm_json_string_false_exit3', 'exit_code': rc, 'arm_status': p['arm_feedback_check']['status'], 'passed': True})

    # --- Part 3: Both Historical Real D435 Captures (175952 & 181103) ---
    for tag, cap_dir, cfg_path in (
        ('175952', DEMO_175952, CFG_175952),
        ('181103', DEMO_181103, CFG_181103),
    ):
        rc_ok, p_ok, _, _ = _run_cli([
            str(cap_dir), '--data-origin', 'historical_real_demo',
            '--metrology-config', str(cfg_path),
            '--out-dir', str(out_dir / f'real_{tag}'),
            '--stem', f'real_{tag}_r3',
        ])
        assert rc_ok == 0 and p_ok['overall_verdict']['status'] == 'pass'
        assert p_ok['camera_metrology']['status'] == 'ok'
        rc_mis, p_mis, _, _ = _run_cli([
            str(cap_dir), '--data-origin', 'field_new_capture',
            '--metrology-config', str(cfg_path),
        ])
        assert rc_mis == 2 and p_mis['overall_verdict']['status'] == 'fail_audit_rejected'
        historical_rows.append({
            'capture': tag,
            'historical_real_demo_exit_code': rc_ok,
            'historical_real_demo_overall': p_ok['overall_verdict']['status'],
            'camera_metrology_status': p_ok['camera_metrology']['status'],
            'n_rois': len(p_ok['camera_metrology']['rois']),
            'n_lengths': len(p_ok['camera_metrology']['length_references']),
            'field_new_capture_mismatch_exit_code': rc_mis,
            'field_new_capture_mismatch_overall': p_mis['overall_verdict']['status'],
            'passed': True,
        })

    report = {
        'schema': 'exp12_round3_metrology_errata_v1',
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'all_passed': True,
        'new_counterexamples_count': len(counterexample_rows),
        'new_counterexamples': counterexample_rows,
        'preserved_regressions': regression_rows,
        'historical_d435_reverification': historical_rows,
    }
    summary_json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('=== [exp12 Round 3] New Metrology Request Counterexamples ===')
    for r in counterexample_rows:
        print(f"  {r['case_id']:34s} | rc={r['exit_code']} | met={r['camera_metrology_status']} | kinds={r['error_kinds']} | fields={r['error_fields']}")
    print('=== [exp12 Round 3] Preserved Regressions & Historical D435 ===')
    for r in regression_rows:
        print(f"  {r['case_id']:44s} | rc={r['exit_code']} | passed={r['passed']}")
    for r in historical_rows:
        print(f"  real_{r['capture']} | demo_rc={r['historical_real_demo_exit_code']} met={r['camera_metrology_status']} | field_mismatch_rc={r['field_new_capture_mismatch_exit_code']}")
    print(f'[exp12 Round 3] Written -> {summary_json_path}')
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--out-dir',
        type=Path,
        default=None,
        help='全新输出目录（若不提供则自动按时间戳创建，禁止覆写已有报告）',
    )
    args = ap.parse_args()
    out_dir = (
        args.out_dir.resolve()
        if args.out_dir is not None
        else (ROOT / 'generated/experiments/exp12_real_offline' / f'{datetime.now().strftime("%Y%m%d_%H%M%S")}_round3_metrology_verify')
    )
    run_all_checks(out_dir)


if __name__ == '__main__':
    main()
