"""M2D.5 针对性修复的纯 CPU 单元测试（零 Isaac Sim 依赖）。

验证：
1. heuristic_grasp_success_proxy / is_high_confidence_grasp 保留合法 0.0 值，仅缺失或 None 回退，
   覆盖 0.0、None、阈值等号与略超阈值，并在历史 M2D-2 全部 111 条可行候选上复验 43/111；
2. PRE_PLAN_CANDIDATE_FEATURE_WHITELIST 与 POST_PLAN_ONLY_FEATURE_KEYS 严格互斥，
   规划前特征校验拒绝一切规划后键（IK、翻转、关节裕度、精确净空、规划后排名与得分）；
3. B5b_Joint_Greedy_ReqPostView 在刚移完底盘且尚未重观察时严格掩蔽抓取动作。
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.tasks.grasp_executor_6dof import (
    OBSERVABLE_CANDIDATE_FEATURE_WHITELIST_SET,
    POST_PLAN_ONLY_FEATURE_KEY_SET,
    PRE_PLAN_CANDIDATE_FEATURE_WHITELIST_SET,
    validate_pre_plan_features,
)
from mobile_manipulator.tasks.mobile_active_actions import ActionCandidate, DynamicActionSet
from mobile_manipulator.tasks.mobile_baselines import (
    _opt_float,
    heuristic_grasp_success_proxy,
    is_high_confidence_grasp,
    score_joint_greedy_action,
)


def _base_good_feats() -> dict:
    return dict(
        min_joint_margin_deg=20.0,
        online_pregrasp_clearance_m=0.025,
        online_approach_clearance_m=0.025,
        palm_vs_est_target_gap_m=0.010,
        corridor_known_free_ratio=1.0,
        corridor_unknown_ratio=0.0,
        corridor_known_occupied_obs_ratio=0.0,
        contact_bilateral_vis=1.0,
        obs_geometry_uncertain=False,
        mv_num_target_views=2,
        rm4d_score=0.95,
    )


class TestM2D5Fixes(unittest.TestCase):
    def test_opt_float_preserves_zero_and_handles_none_or_missing(self):
        d = {'a': 0.0, 'b': None, 'c': -0.0, 'd': 0.25}
        self.assertEqual(_opt_float(d, 'a', 1.0), 0.0)
        self.assertEqual(_opt_float(d, 'b', 1.0), 1.0)
        self.assertEqual(_opt_float(d, 'c', 1.0), 0.0)
        self.assertEqual(_opt_float(d, 'd', 1.0), 0.25)
        self.assertEqual(_opt_float(d, 'missing', 1.0), 1.0)

    def test_high_confidence_zero_none_and_boundary_thresholds(self):
        f_zero = _base_good_feats()
        self.assertTrue(is_high_confidence_grasp(f_zero))
        self.assertGreater(heuristic_grasp_success_proxy(f_zero), 0.85)

        # None 或缺失走廊占比时应保守回退至 1.0 -> 不满足高置信
        f_none_unk = dict(f_zero, corridor_unknown_ratio=None)
        self.assertFalse(is_high_confidence_grasp(f_none_unk))
        f_miss_obs = dict(f_zero)
        del f_miss_obs['corridor_known_occupied_obs_ratio']
        self.assertFalse(is_high_confidence_grasp(f_miss_obs))

        # 精确阈值等号处应通过
        f_eq = dict(
            f_zero,
            min_joint_margin_deg=12.0,
            online_pregrasp_clearance_m=0.012,
            online_approach_clearance_m=0.012,
            palm_vs_est_target_gap_m=0.004,
            corridor_unknown_ratio=0.30,
            corridor_known_occupied_obs_ratio=0.05,
            contact_bilateral_vis=0.45,
        )
        # 校验边界条件本身（放宽 min_proxy=0.0 单独测门槛等号与越界）
        self.assertTrue(is_high_confidence_grasp(f_eq, min_margin_deg=12.0, min_proxy=0.0))
        self.assertFalse(is_high_confidence_grasp(dict(f_eq, corridor_unknown_ratio=0.3001), min_margin_deg=12.0, min_proxy=0.0))
        self.assertFalse(is_high_confidence_grasp(dict(f_eq, corridor_known_occupied_obs_ratio=0.0501), min_margin_deg=12.0, min_proxy=0.0))
        self.assertFalse(is_high_confidence_grasp(dict(f_eq, min_joint_margin_deg=11.99), min_margin_deg=12.0, min_proxy=0.0))
        self.assertFalse(is_high_confidence_grasp(dict(f_eq, online_approach_clearance_m=0.0119), min_margin_deg=12.0, min_proxy=0.0))
        self.assertFalse(is_high_confidence_grasp(dict(f_eq, palm_vs_est_target_gap_m=0.0039), min_margin_deg=12.0, min_proxy=0.0))
        self.assertFalse(is_high_confidence_grasp(dict(f_eq, contact_bilateral_vis=0.449), min_margin_deg=12.0, min_proxy=0.0))

    def test_reproduce_codex_43_of_111_on_archived_m2d2(self):
        fp = ROOT / 'generated/experiments/exp03d_mobile_joint_greedy/20261216_173904_m2d2_baselines_exp03c_shelf35_oracle/exploratory_ch3_dataset.jsonl'
        if not fp.exists():
            self.skipTest('Archived M2D-2 dataset not present')
        rows = [json.loads(line) for line in fp.open('r', encoding='utf-8') if line.strip()]
        feas = [r for r in rows if r.get('planning_feasible')]
        self.assertEqual(len(feas), 111)
        n_hc_12 = sum(1 for r in feas if is_high_confidence_grasp(r['features'], min_margin_deg=12.0))
        n_hc_15 = sum(1 for r in feas if is_high_confidence_grasp(r['features'], min_margin_deg=15.0))
        self.assertEqual(n_hc_12, 43)
        self.assertEqual(n_hc_15, 43)

    def test_pre_plan_whitelist_strictly_excludes_post_plan_keys(self):
        self.assertTrue(PRE_PLAN_CANDIDATE_FEATURE_WHITELIST_SET.isdisjoint(POST_PLAN_ONLY_FEATURE_KEY_SET))
        self.assertEqual(
            PRE_PLAN_CANDIDATE_FEATURE_WHITELIST_SET | POST_PLAN_ONLY_FEATURE_KEY_SET,
            OBSERVABLE_CANDIDATE_FEATURE_WHITELIST_SET,
        )
        for bad_k in POST_PLAN_ONLY_FEATURE_KEY_SET:
            with self.assertRaises(ValueError):
                validate_pre_plan_features({'rm4d_score': 0.9, bad_k: 1})
        for meta_k in ('target_mask_iou', 'frame_bias_mm', 'noise_condition', 'scenario_id'):
            with self.assertRaises(ValueError):
                validate_pre_plan_features({'rm4d_score': 0.9, meta_k: 1})

    def test_joint_greedy_require_post_move_view_masking(self):
        ga = ActionCandidate(action_id='grasp:cand_00', kind='grasp', features=_base_good_feats())
        dummy_set = DynamicActionSet(
            step_index=2,
            base_pose_task=None,
            target_ever_found=True,
            can_grasp_now=True,
            pipeline_result=None,
            online_validator=None,
            grasp_actions=[ga],
        )
        u_allow = score_joint_greedy_action(ga, dummy_set, num_base_moves=1, views_since_last_move=0, require_post_move_view=False)
        u_mask = score_joint_greedy_action(ga, dummy_set, num_base_moves=1, views_since_last_move=0, require_post_move_view=True)
        u_after = score_joint_greedy_action(ga, dummy_set, num_base_moves=1, views_since_last_move=1, require_post_move_view=True)
        self.assertGreater(u_allow, 0.8)
        self.assertEqual(u_mask, -1.0)
        self.assertGreater(u_after, 0.8)


if __name__ == '__main__':
    unittest.main(verbosity=2)
