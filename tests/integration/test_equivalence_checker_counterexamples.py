"""抓姿等价性严格判据反例自证与容差边界离线测试。

以真实 Stage 0 基准数据（GraspGen-X 64 条 / EdgeGraspNet 50 条 / VGN 1 条）为蓝本，
构造等数量但包含错位、换序、改 ID、双轴偏转、夹宽误差、分数漂移、可选字段有无失配、
NaN/Inf、零模向量与夹爪约定篡改等合成反例，证明自动判据能够 100% 捕获并拒绝对照。
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
EXP11_DIR = ROOT / 'launch' / 'experiments' / 'exp11_module_check'
for p in (ROOT, EXP11_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from equivalence_checks import (
    PROPOSAL_TOLERANCE_PROFILES,
    assert_proposals_equivalent,
    compare_curobo_plan_strict,
    evaluate_proposal_equivalence,
)

BASELINE_DIR = ROOT / 'generated' / 'experiments' / 'exp11_module_check' / '20261222_pre_refactor_baseline'


def _rotate_vec_deg(vec: list[float], deg: float) -> list[float]:
    v = np.asarray(vec, dtype=np.float64)
    v = v / np.linalg.norm(v)
    ref = np.array([1.0, 0.0, 0.0]) if abs(v[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    axis = np.cross(v, ref)
    axis = axis / np.linalg.norm(axis)
    orth = np.cross(axis, v)
    rad = math.radians(deg)
    return (math.cos(rad) * v + math.sin(rad) * orth).tolist()


class StrictProposalEquivalenceCounterexampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ggx = json.loads((BASELINE_DIR / 'graspgenx_diff_live_baseline.json').read_text(encoding='utf-8'))['proposals']
        cls.edge = json.loads((BASELINE_DIR / 'edgegrasp_std_live_baseline.json').read_text(encoding='utf-8'))['proposals']
        cls.vgn = json.loads((BASELINE_DIR / 'curobo_env_vgn_baseline.json').read_text(encoding='utf-8'))['target_proposals']

    def test_baselines_pass_self_identity_strictly(self) -> None:
        for label, data, prof in (
            ('graspgenx_diff', self.ggx, 'gpu_fp32_diffusion'),
            ('edgegrasp_std', self.edge, 'gpu_fp32_network'),
            ('vgn_pretrained', self.vgn, 'cpu_deterministic'),
        ):
            ev = assert_proposals_equivalent(data, copy.deepcopy(data), profile=prof, label=label)
            self.assertTrue(ev['passed'])
            self.assertTrue(ev['comparison']['all_finite'])
            self.assertTrue(ev['comparison']['optional_presence_exact'])
            self.assertTrue(ev['comparison']['meta_fields_exact'])

    def test_equal_count_counterexamples_are_all_caught_on_graspgenx(self) -> None:
        base = self.ggx
        self.assertEqual(len(base), 64)

        def mutate(fn):
            m = copy.deepcopy(base)
            fn(m)
            self.assertEqual(len(m), len(base))  # strictly equal count!
            return m

        counterexamples = [
            ('pos_shift_0p5mm', mutate(lambda m: m[10]['grasp_center'].__setitem__(0, m[10]['grasp_center'][0] + 0.0005)), 'max_pos_diff_mm'),
            ('order_swap_same_set', mutate(lambda m: (m.__setitem__(0, base[1]), m.__setitem__(1, base[0]))), 'ids_or_order_mismatch'),
            ('id_rename', mutate(lambda m: m[5].__setitem__('candidate_id', 'wrong_id')), 'ids_or_order_mismatch'),
            ('approach_rot_0p5deg', mutate(lambda m: m[3].__setitem__('approach_dir', _rotate_vec_deg(m[3]['approach_dir'], 0.5))), 'max_approach_diff_deg'),
            ('closing_rot_0p5deg', mutate(lambda m: m[7].__setitem__('closing_dir', _rotate_vec_deg(m[7]['closing_dir'], 0.5))), 'max_closing_diff_deg'),
            ('width_shift_0p5mm', mutate(lambda m: m[2].__setitem__('predicted_width_m', m[2]['predicted_width_m'] + 0.0005)), 'max_width_diff_mm'),
            ('score_shift_0p01', mutate(lambda m: m[4].__setitem__('raw_quality_score', m[4]['raw_quality_score'] - 0.01)), 'max_score_diff'),
            ('optional_missing_grasp_depth', mutate(lambda m: m[6].__setitem__('grasp_depth_m', None)), 'optional_field_presence_mismatch'),
            ('optional_extra_preopen', mutate(lambda m: m[8].__setitem__('pregrasp_opening_m', 0.05)), 'optional_field_presence_mismatch'),
            ('nan_in_center', mutate(lambda m: m[9]['grasp_center'].__setitem__(2, float('nan'))), 'nonfinite_or_degenerate_values'),
            ('inf_in_score', mutate(lambda m: m[11].__setitem__('raw_quality_score', float('inf'))), 'nonfinite_or_degenerate_values'),
            ('zero_norm_approach', mutate(lambda m: m[12].__setitem__('approach_dir', [0.0, 0.0, 0.0])), 'nonfinite_or_degenerate_values'),
            ('convention_mismatch', mutate(lambda m: m[0].__setitem__('gripper_convention', 'platform_xarm_parallel')), 'meta_field_mismatch'),
        ]
        for name, bad_list, expected_reason_prefix in counterexamples:
            with self.subTest(counterexample=name):
                ev = evaluate_proposal_equivalence(base, bad_list, profile='gpu_fp32_diffusion')
                self.assertFalse(ev['passed'], msg=f'{name} should have been rejected!')
                self.assertTrue(
                    any(r.startswith(expected_reason_prefix) for r in ev['reasons']),
                    msg=f'{name}: expected reason starting with {expected_reason_prefix!r}, got {ev["reasons"]}',
                )

    def test_edgegrasp_and_vgn_counterexamples(self) -> None:
        # EdgeGrasp: extra tcp_offset_z_m where baseline is None, and closing axis rotation
        e_bad_opt = copy.deepcopy(self.edge)
        e_bad_opt[0]['tcp_offset_z_m'] = 0.055
        ev_opt = evaluate_proposal_equivalence(self.edge, e_bad_opt, profile='gpu_fp32_network')
        self.assertFalse(ev_opt['passed'])
        self.assertTrue(any(r.startswith('optional_field_presence_mismatch') for r in ev_opt['reasons']))

        e_bad_rot = copy.deepcopy(self.edge)
        e_bad_rot[15]['closing_dir'] = _rotate_vec_deg(e_bad_rot[15]['closing_dir'], 0.2)
        ev_rot = evaluate_proposal_equivalence(self.edge, e_bad_rot, profile='gpu_fp32_network')
        self.assertFalse(ev_rot['passed'])
        self.assertTrue(any(r.startswith('max_closing_diff_deg') for r in ev_rot['reasons']))

        # VGN: tiny 0.01 mm shift exceeds cpu_deterministic 1e-4 mm tolerance
        v_bad_pos = copy.deepcopy(self.vgn)
        v_bad_pos[0]['grasp_center'][0] += 1e-5
        ev_vgn = evaluate_proposal_equivalence(self.vgn, v_bad_pos, profile='cpu_deterministic')
        self.assertFalse(ev_vgn['passed'])
        self.assertTrue(any(r.startswith('max_pos_diff_mm') for r in ev_vgn['reasons']))

        # VGN: NaN in predicted_width_m
        v_bad_nan = copy.deepcopy(self.vgn)
        v_bad_nan[0]['predicted_width_m'] = float('nan')
        ev_vnan = evaluate_proposal_equivalence(self.vgn, v_bad_nan, profile='cpu_deterministic')
        self.assertFalse(ev_vnan['passed'])
        self.assertTrue(any(r.startswith('nonfinite_or_degenerate_values') for r in ev_vnan['reasons']))

    def test_curobo_strict_comparator_detects_endpoint_and_obb_drift(self) -> None:
        cplan = json.loads((BASELINE_DIR / 'curobo_grasp_planner_baseline.json').read_text(encoding='utf-8'))['cases'][0]
        # Identical dict mapped to pipeline result schema passes
        good = copy.deepcopy(cplan)
        good['backend_stage_status'] = good['curobo_stage_status']
        res_ok = compare_curobo_plan_strict(cplan, good)
        self.assertTrue(res_ok['passed'], msg=res_ok)
        self.assertEqual(res_ok['max_segment_endpoint_q_diff_rad'], 0.0)

        # Endpoint drift on shelf_extract (>0.05 rad) rejected
        bad_ep = copy.deepcopy(good)
        bad_ep['segment_endpoints']['shelf_extract'][2] += 0.20
        res_ep = compare_curobo_plan_strict(cplan, bad_ep)
        self.assertFalse(res_ep['passed'])
        self.assertTrue(any(r.startswith('segment_endpoint_q_diff:shelf_extract') for r in res_ep['reasons']))

        # OBB external clearance drift (>2 mm) rejected
        bad_obb = copy.deepcopy(good)
        bad_obb['extract_validation']['min_external_clearance_m'] -= 0.005
        res_obb = compare_curobo_plan_strict(cplan, bad_obb)
        self.assertFalse(res_obb['passed'])
        self.assertTrue(any(r.startswith('obb_ext_clearance_diff_mm:extract_validation') for r in res_obb['reasons']))


if __name__ == '__main__':
    unittest.main()
