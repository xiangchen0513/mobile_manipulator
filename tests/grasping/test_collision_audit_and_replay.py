"""纯 CPU 单元测试：夹爪碰撞检查最小正反例（含仅给点云路径与持物代理）及离线观测回放隔离性。"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.perception.grasp_interface import (
    GraspCandidateProposal,
    GraspObservationInput,
    GripperFrameAdapter,
    build_online_held_proxy_from_points,
    check_adapted_grasp_online_collisions,
    evaluate_proposals_four_stages,
)
from mobile_manipulator.perception.observation_replay import (
    load_offline_gt_case,
    load_online_observation_case,
    save_observation_case,
)
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.scene.unified_shelf_scene import UnifiedShelfSceneCfg
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_observed_box_shape,
    build_static_fixture_shapes,
)


def _sample_box_points(center, size, n_per_axis=6) -> np.ndarray:
    cx, cy, cz = center
    dx, dy, dz = size
    xs = np.linspace(cx - 0.5 * dx, cx + 0.5 * dx, n_per_axis)
    ys = np.linspace(cy - 0.5 * dy, cy + 0.5 * dy, n_per_axis)
    zs = np.linspace(cz - 0.5 * dz, cz + 0.5 * dz, n_per_axis)
    pts = []
    # 表面点采样
    for sx in (xs[0], xs[-1]):
        yy, zz = np.meshgrid(ys, zs, indexing='ij')
        pts.append(np.column_stack([np.full(yy.size, sx), yy.ravel(), zz.ravel()]))
    for sy in (ys[0], ys[-1]):
        xx, zz = np.meshgrid(xs, zs, indexing='ij')
        pts.append(np.column_stack([xx.ravel(), np.full(xx.size, sy), zz.ravel()]))
    for sz in (zs[0], zs[-1]):
        xx, yy = np.meshgrid(xs, ys, indexing='ij')
        pts.append(np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, sz)]))
    return np.vstack(pts)


class TestCollisionAuditAndReplay(unittest.TestCase):
    def setUp(self):
        self.cfg = UnifiedShelfSceneCfg(shelf_clearance_m=0.35, include_side_walls=True, include_back_wall=True)
        self.static_shapes = build_static_fixture_shapes(self.cfg)
        self.planner = GraspPlanner6D(table_height_m=self.cfg.shelf_floor_height)
        self.adapter = GripperFrameAdapter()
        self.q_home = np.array([-0.0698, -1.6406, -0.0454, -0.0087, 1.6965, -0.0401], dtype=np.float64)
        self.base = (0.28, 0.0, 0.0)
        # 标准轻盒观测点云（76 x 56 x 95 mm @ (1.05, 0.0, 0.5475)）
        self.target_pts = _sample_box_points((1.05, 0.0, 0.5475), (0.076, 0.056, 0.095))

    def test_pointcloud_only_valid_vs_all_violation_counterexamples(self):
        """仅给点云（est_geometry=None）时，合法抓姿与四类故意违规反例必须精确区分。"""
        static_val = UsdCollisionValidator.from_observed_scene(self.static_shapes, [])
        obs_pc_only = GraspObservationInput(
            target_points_w=self.target_pts,
            obstacle_points_w=np.empty((0, 3), dtype=np.float64),
            base_pose_w=self.base,
            est_geometry=None,  # 关键：无几何拟合，纯点云路径！
        )

        # 1) 合法抓姿：宽 56mm，预开口 80mm，tcp_z=0.148 -> 预期夹持接触>0，0非预期碰撞，自动构造点云持物代理并通过规划
        prop_valid = GraspCandidateProposal(
            candidate_id='valid_pc',
            source_method='external_pc_test',
            grasp_center=(1.05, 0.0, 0.56),
            approach_dir=(1.0, 0.0, 0.0),
            closing_dir=(0.0, 1.0, 0.0),
            predicted_width_m=0.056,
            pregrasp_opening_m=0.080,
            tcp_offset_z_m=0.148,
            raw_quality_score=0.95,
        )
        res_ok = evaluate_proposals_four_stages(
            [prop_valid], obs_pc_only, adapter=self.adapter, planner=self.planner,
            validator=static_val, q_plan_start=self.q_home, k_plan_budget=8,
        )
        self.assertEqual(res_ok.n_stage3_plan_feasible, 1)
        self.assertTrue(res_ok.held_object_checked)
        self.assertEqual(res_ok.held_object_proxy_source, 'observed_target_pointcloud_aabb')
        self.assertIn('unobserved_backside', res_ok.held_object_unknown_note)
        self.assertTrue(res_ok.planned_feasible[0].plan.held_object_checked)
        self.assertGreater(res_ok.planned_feasible[0].online_collision_audit['expected_clamping_target_points'], 0)

        # 2) 反例 A：掌部撞目标（故意把 tcp_offset_z 缩短到 0.115 m，使 link6 掌面直接压进盒体前沿）
        prop_palm_hit = GraspCandidateProposal(
            candidate_id='bad_palm',
            source_method='external_pc_test',
            grasp_center=(1.05, 0.0, 0.56),
            approach_dir=(1.0, 0.0, 0.0),
            closing_dir=(0.0, 1.0, 0.0),
            predicted_width_m=0.056,
            pregrasp_opening_m=0.080,
            tcp_offset_z_m=0.115,
            raw_quality_score=0.99,
        )
        res_palm = evaluate_proposals_four_stages(
            [prop_palm_hit], obs_pc_only, adapter=self.adapter, planner=self.planner,
            validator=static_val, q_plan_start=self.q_home, k_plan_budget=8,
        )
        self.assertEqual(res_palm.n_stage3_plan_feasible, 0)
        self.assertGreater(res_palm.collision_audit_summary['n_palm_target_rej'], 0)

        # 3) 反例 B：手指提前碰目标（物体实际宽 56mm，外部预测 width=24mm / preopen=44mm -> 双指在接近时直接撞击目标两侧）
        prop_finger_hit = GraspCandidateProposal(
            candidate_id='bad_finger_narrow',
            source_method='external_pc_test',
            grasp_center=(1.05, 0.0, 0.56),
            approach_dir=(1.0, 0.0, 0.0),
            closing_dir=(0.0, 1.0, 0.0),
            predicted_width_m=0.024,
            pregrasp_opening_m=0.044,
            tcp_offset_z_m=0.148,
            raw_quality_score=0.99,
        )
        res_finger = evaluate_proposals_four_stages(
            [prop_finger_hit], obs_pc_only, adapter=self.adapter, planner=self.planner,
            validator=static_val, q_plan_start=self.q_home, k_plan_budget=8,
        )
        self.assertEqual(res_finger.n_stage3_plan_feasible, 0)
        self.assertGreater(res_finger.collision_audit_summary['n_finger_early_rej'], 0)

        # 4) 反例 C：闭合夹到邻物（在两指预开口内腔 y ∈ [+0.025, +0.036] 放一个细长邻物，预开口双指外侧可能未碰，但闭合瞬间必然夹住！）
        pinch_obs_pts = _sample_box_points((1.05, 0.032, 0.56), (0.014, 0.010, 0.040), n_per_axis=4)
        pinch_obs_shape = build_observed_box_shape('pinch_neighbor', (1.043, 0.027, 0.54), (1.057, 0.037, 0.58))
        val_pinch = UsdCollisionValidator.from_observed_scene(self.static_shapes, [pinch_obs_shape])
        obs_pinch = GraspObservationInput(
            target_points_w=self.target_pts,
            obstacle_points_w=pinch_obs_pts,
            base_pose_w=self.base,
            est_geometry=None,
        )
        # 4a) 在线点云层检查捕获
        res_pinch_pc = evaluate_proposals_four_stages(
            [prop_valid], obs_pinch, adapter=self.adapter, planner=self.planner,
            validator=val_pinch, q_plan_start=self.q_home, k_plan_budget=8,
        )
        self.assertEqual(res_pinch_pc.n_stage3_plan_feasible, 0)
        self.assertGreater(res_pinch_pc.collision_audit_summary['n_closing_obs_rej'], 0)
        # 4b) 即使关闭点云预检，规划器内 check_gripper_closing_sweep 也必须捕获！
        res_pinch_plan = evaluate_proposals_four_stages(
            [prop_valid], obs_pinch, adapter=self.adapter, planner=self.planner,
            validator=val_pinch, q_plan_start=self.q_home, k_plan_budget=8,
            enable_online_gripper_target_check=False, check_closing_sweep=True,
        )
        self.assertEqual(res_pinch_plan.n_stage3_plan_feasible, 0)
        self.assertGreater(res_pinch_plan.collision_audit_summary['n_closing_sweep_plan_rej'], 0)

        # 5) 反例 D：持物出架刮蹭（高箱目标点云上沿到 z=0.825 m，微抬 40 mm 后必然撞 0.85 m 货架顶板！
        #    仅靠点云自动构造的持物代理必须拦截，不能静默放过！）
        tall_pts = _sample_box_points((1.05, 0.0, 0.665), (0.060, 0.050, 0.320))  # z ∈ [0.505, 0.825]
        obs_tall = GraspObservationInput(
            target_points_w=tall_pts,
            obstacle_points_w=np.empty((0, 3), dtype=np.float64),
            base_pose_w=self.base,
            est_geometry=None,
        )
        prop_tall = GraspCandidateProposal(
            candidate_id='tall_hit_ceiling',
            source_method='external_pc_test',
            grasp_center=(1.05, 0.0, 0.60),
            approach_dir=(1.0, 0.0, 0.0),
            closing_dir=(0.0, 1.0, 0.0),
            predicted_width_m=0.050,
            pregrasp_opening_m=0.074,
            tcp_offset_z_m=0.148,
            raw_quality_score=0.95,
        )
        res_tall = evaluate_proposals_four_stages(
            [prop_tall], obs_tall, adapter=self.adapter, planner=self.planner,
            validator=static_val, q_plan_start=self.q_home, k_plan_budget=8,
        )
        self.assertTrue(res_tall.held_object_checked)
        self.assertEqual(res_tall.n_stage3_plan_feasible, 0)
        self.assertGreater(
            res_tall.stage3_failure_stages.get('L4_shelf_extract', 0) + res_tall.stage3_failure_stages.get('L4_micro_lift', 0),
            0,
            res_tall.stage3_failure_stages,
        )

    def test_missing_held_spec_is_explicitly_marked_unchecked_and_never_passes_safe(self):
        """既无 est_geometry 又无 target_points_w 时，必须明确标为未检查且禁止计为安全通过。"""
        static_val = UsdCollisionValidator.from_observed_scene(self.static_shapes, [])
        obs_empty = GraspObservationInput(
            target_points_w=np.empty((0, 3), dtype=np.float64),
            obstacle_points_w=np.empty((0, 3), dtype=np.float64),
            base_pose_w=self.base,
            est_geometry=None,
        )
        prop = GraspCandidateProposal(
            candidate_id='no_cloud',
            source_method='external_pc_test',
            grasp_center=(1.05, 0.0, 0.56),
            approach_dir=(1.0, 0.0, 0.0),
            closing_dir=(0.0, 1.0, 0.0),
            predicted_width_m=0.050,
            pregrasp_opening_m=0.074,
            tcp_offset_z_m=0.148,
            raw_quality_score=0.95,
        )
        res = evaluate_proposals_four_stages(
            [prop], obs_empty, adapter=self.adapter, planner=self.planner,
            validator=static_val, q_plan_start=self.q_home, k_plan_budget=8,
            require_held_object_check=True,
        )
        self.assertFalse(res.held_object_checked)
        self.assertEqual(res.held_object_proxy_source, 'none_unchecked')
        self.assertEqual(res.n_stage3_plan_feasible, 0)
        self.assertEqual(res.collision_audit_summary['n_held_unchecked_rej'], 1)

    def test_observation_save_and_online_offline_separation(self):
        """验证观测落盘与纯在线加载严格隔离离线真值，且支持 open_table_mixed 场景配置。"""
        cfg_tab = get_scene_cfg('exp04_table50_mixed')
        self.assertEqual(cfg_tab.rack_style, 'open_table')
        self.assertFalse(cfg_tab.include_ceiling)
        names = {o.name for o in cfg_tab.objects}
        self.assertIn('box', names)
        self.assertIn('ycb_008_pudding_box', names)
        self.assertIn('ycb_025_mug', names)

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / 'case_demo'
            save_observation_case(
                cdir,
                case_id='case_demo',
                scene_name='exp04_table50_mixed',
                scene_version='batch1_v1',
                seed=20261218,
                target_class='box',
                floor_z_m=0.50,
                shelf_front_edge_x=0.90,
                shelf_clearance_m=0.35,
                retract_mode='shelf_extract',
                base_pose_w=self.base,
                q_home=self.q_home,
                q_start_canon=self.q_home,
                static_fixture_shapes=build_static_fixture_shapes(cfg_tab),
                views_data=[dict(
                    view_name='SV_front_mid',
                    rgb=np.zeros((24, 32, 3), dtype=np.uint8),
                    depth_m=np.full((24, 32), 0.5, dtype=np.float32),
                    valid_depth=np.ones((24, 32), dtype=bool),
                    K=np.eye(3, dtype=np.float64),
                    T_world_optical=np.eye(4, dtype=np.float64),
                    target_mask=np.zeros((24, 32), dtype=bool),
                    obstacle_mask=np.zeros((24, 32), dtype=bool),
                    q_view_actual=self.q_home,
                    base_pose_w=self.base,
                )],
                offline_gt_meta=dict(target_object='box', asset_source='builtin', active_objects={'box': [1.05, 0.0, 0.0]}, neighbor_objects={}),
                offline_gt_arrays=dict(gt_target_pos=np.array([1.05, 0.0, 0.5475]), gt_target_quat=np.array([1, 0, 0, 0]), gt_scene_body_poses={'Obj_box': np.eye(4)}),
            )
            # 即使删除离线真值文件，纯在线加载也必须正常工作！
            (cdir / 'offline_gt_meta.json').unlink()
            (cdir / 'offline_gt.npz').unlink()
            online_case = load_online_observation_case(cdir)
            self.assertEqual(online_case.case_id, 'case_demo')
            self.assertEqual(online_case.depth_unit, 'm')
            self.assertEqual(len(online_case.views), 1)


if __name__ == '__main__':
    unittest.main()
