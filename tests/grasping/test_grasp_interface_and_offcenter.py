"""纯 CPU 单元测试：最小通用抓取候选接口、夹爪帧适配器与非居中解析几何基线（A/B/C）。"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.perception.grasp_interface import (
    GRIPPER_CONVENTIONS,
    GraspCandidateProposal,
    GraspObservationInput,
    GripperFrameAdapter,
    evaluate_proposals_four_stages,
)
from mobile_manipulator.perception.observed_grasp_candidates import SingleViewGeometryEstimate
from mobile_manipulator.perception.offcenter_grasp_generator import (
    CenteredAnalyticalGraspGenerator,
    OffCenterAnalyticalGraspGenerator,
    OffCenterGraspConfig,
    make_grasp_generator,
)
from mobile_manipulator.scene.unified_shelf_scene import UnifiedShelfSceneCfg
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_static_fixture_shapes,
)


class TestGraspInterfaceAndOffCenter(unittest.TestCase):
    def setUp(self):
        self.cfg = UnifiedShelfSceneCfg()
        self.planner = GraspPlanner6D(table_height_m=self.cfg.shelf_floor_height)
        self.static_val = UsdCollisionValidator.from_observed_scene(
            build_static_fixture_shapes(self.cfg), [],
        )
        self.adapter = GripperFrameAdapter()
        self.q_home = np.array([-0.0698, -1.6406, -0.0454, -0.0087, 1.6965, -0.0401], dtype=np.float64)

    def test_external_gripper_conventions_are_explicitly_transformed_not_blindly_passed(self):
        # 构造模拟 Contact-GraspNet（Z=approach, X=closing, 原点在掌基 0.1034m 后）的相机系候选
        T_w_cam = np.eye(4, dtype=np.float64)
        T_w_cam[:3, 3] = [0.60, 0.00, 0.70]
        # 相机光学系：Z 指向 +X_w，X 指向 -Y_w，Y 指向 -Z_w
        T_w_cam[:3, 0] = [0.0, -1.0, 0.0]
        T_w_cam[:3, 1] = [0.0, 0.0, -1.0]
        T_w_cam[:3, 2] = [1.0, 0.0, 0.0]

        obs = GraspObservationInput(
            target_points_w=np.array([[1.05, 0.0, 0.55], [1.08, 0.0, 0.55]], dtype=np.float64),
            obstacle_points_w=np.empty((0, 3), dtype=np.float64),
            base_pose_w=(0.28, 0.0, 0.0),
            T_world_camera_latest=T_w_cam,
            est_geometry=None,  # 外部网络不强制几何拟合！
        )
        # 在相机系下：原点在 (0, 0, 0.3466)，R_c = I -> Z_c=+X_w(approach), X_c=-Y_w(closing)
        prop_cgn = GraspCandidateProposal(
            candidate_id='cgn_01',
            source_method='mock_contact_graspnet',
            grasp_center=(0.0, 0.0, 0.3466),
            approach_dir=(0.0, 0.0, 1.0),
            closing_dir=(1.0, 0.0, 0.0),
            rotation_matrix_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            predicted_width_m=0.052,
            raw_quality_score=0.91,
            frame_id='camera',
            units='m',
            gripper_convention='contact_graspnet_panda',
        )
        ad = self.adapter.adapt(prop_cgn, obs, planner=self.planner)
        self.assertTrue(ad.adapted_ok and ad.l1_ok, ad)
        # 掌基平移 +0.1034m 沿 +Z_c (+X_w)：0.60 + 0.3466 + 0.1034 = 1.0500 m
        self.assertAlmostEqual(ad.world_grasp_center[0], 1.0500, places=3)
        self.assertAlmostEqual(ad.world_approach_dir[0], 1.0, places=5)
        self.assertAlmostEqual(abs(ad.world_closing_dir[1]), 1.0, places=5)
        # 无 est_geometry 时仍能按目标点云后缘 (1.08m) 推出 extract_clear_x = 0.90 - 0.03 - 0.045 = 0.825
        self.assertAlmostEqual(ad.adapted_extract_clear_x_m, 0.825, places=3)

        # 构造模拟 GraspNet-1B（X=approach, Y=closing, depth=0.03m, width=95mm 超我方 80mm 安全上限）
        R_gn = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        prop_gn_wide = GraspCandidateProposal(
            candidate_id='gn_wide',
            source_method='mock_graspnet',
            grasp_center=(1.02, 0.0, 0.56),
            approach_dir=(1.0, 0.0, 0.0),
            closing_dir=(0.0, 1.0, 0.0),
            rotation_matrix_3x3=tuple(tuple(float(v) for v in row) for row in R_gn),
            predicted_width_m=0.095,
            grasp_depth_m=0.030,
            frame_id='world',
            gripper_convention='graspnet_1b_api',
        )
        ad_wide = self.adapter.adapt(prop_gn_wide, obs, planner=self.planner)
        self.assertTrue(ad_wide.adapted_ok)
        self.assertFalse(ad_wide.l1_ok)  # 必须拦截超 80 mm 外部候选！
        self.assertAlmostEqual(ad_wide.world_grasp_center[0], 1.05, places=4)

        # 未知夹爪约定必须显式拒止，严禁静默透传
        prop_bad = GraspCandidateProposal(
            candidate_id='bad', source_method='unknown',
            grasp_center=(1.05, 0.0, 0.56), approach_dir=(1.0, 0.0, 0.0), closing_dir=(0.0, 1.0, 0.0),
            predicted_width_m=0.05, gripper_convention='unregistered_hand',
        )
        ad_bad = self.adapter.adapt(prop_bad, obs, planner=self.planner)
        self.assertFalse(ad_bad.adapted_ok)
        self.assertIn('unknown_gripper_convention', ad_bad.reject_reason)

    def test_four_stage_eval_works_without_geometry_fit_or_rm4d(self):
        # 直接由原始 6-DoF 外部提案送入四阶段评测（无 est_geometry、无 RM4D），应可直接完成规划
        obs = GraspObservationInput(
            target_points_w=np.array([[1.02, 0.0, 0.55], [1.08, 0.0, 0.55]], dtype=np.float64),
            obstacle_points_w=np.empty((0, 3), dtype=np.float64),
            base_pose_w=(0.28, 0.0, 0.0),
            est_geometry=None,
        )
        props = [
            GraspCandidateProposal(
                candidate_id='ext_ok', source_method='mock_pointcloud_net',
                grasp_center=(1.05, 0.0, 0.56),
                approach_dir=(math.sin(math.radians(75.0)), 0.0, -math.cos(math.radians(75.0))),
                closing_dir=(0.0, 1.0, 0.0),
                predicted_width_m=0.050, raw_quality_score=0.95,
                gripper_convention='xarm_parallel_internal',
            ),
            GraspCandidateProposal(
                candidate_id='ext_too_wide', source_method='mock_pointcloud_net',
                grasp_center=(1.05, 0.0, 0.56),
                approach_dir=(1.0, 0.0, 0.0), closing_dir=(0.0, 1.0, 0.0),
                predicted_width_m=0.095, raw_quality_score=0.99,
                gripper_convention='xarm_parallel_internal',
            ),
        ]
        res = evaluate_proposals_four_stages(
            props, obs, adapter=self.adapter, planner=self.planner,
            validator=self.static_val, q_plan_start=self.q_home,
            k_plan_budget=16, rm4d=None, rm4d_min_threshold=None,
        )
        self.assertEqual(res.n_stage1_raw_proposals, 2)
        self.assertEqual(res.n_stage2_adapted_ok, 2)
        self.assertEqual(res.n_stage2_l1_pass, 1)
        self.assertEqual(res.n_stage3_entered_plan, 1)
        self.assertEqual(res.n_stage3_plan_feasible, 1)

    def test_offcenter_recovers_long_pudding_box_and_updates_extract_distance(self):
        # 复现任务六 2-view 008_pudding_box（104.5 x 31.7 x 89.8 mm, 真实长 114.2 mm）：
        # A 居中应 0 候选（100% 触掌）；B/C 均严格保留掌筛 >=1mm 仍可恢复大量可行前偏捏持候选；
        # 且 C 的 extract_clear_x 必须显著小于 B（更深抽出，确保完整盒尾离架）！
        est_b = SingleViewGeometryEstimate(
            valid=True, est_shape='cuboid',
            est_center_w=(1.0461, 0.0028, 0.5449),
            est_size_xyz=(0.03173, 0.10335, 0.08979),
            est_yaw_rad=math.radians(-87.72),
        )
        obs = GraspObservationInput(
            target_points_w=np.empty((0, 3), dtype=np.float64),
            obstacle_points_w=np.empty((0, 3), dtype=np.float64),
            base_pose_w=(0.28, 0.0, 0.0),
            est_geometry=est_b,
        )
        gen_a = make_grasp_generator('centered_analytical')
        gen_b = make_grasp_generator('offcenter_pos_only')
        gen_c = make_grasp_generator('offcenter_analytical')

        pa = gen_a.generate(obs)
        pb = gen_b.generate(obs)
        pc = gen_c.generate(obs)
        self.assertEqual(len(pa), 0)
        self.assertGreater(len(pb), 0)
        self.assertEqual(len(pb), len(pc))
        # 所有非居中候选必须严格满足掌部净空 >= 1.0 mm，严禁放开掌筛
        for p in pc:
            self.assertGreaterEqual(p.metadata['palm_gap_mm'], 1.0)
            self.assertGreater(p.metadata['front_shift_mm'], 0.0)
        # C 的抽出目标 X 必须比 B 更靠外（更小），差值等于前偏量
        self.assertLess(pc[0].extract_clear_x_m, pb[0].extract_clear_x_m - 0.008)

        # 且在统一规划器下 C 应真实产出可行完整出架规划解
        ev_c = evaluate_proposals_four_stages(
            pc, obs, adapter=self.adapter, planner=self.planner,
            validator=self.static_val, q_plan_start=self.q_home, k_plan_budget=16,
        )
        self.assertGreater(ev_c.n_stage3_plan_feasible, 0)

    def test_offcenter_recovers_broadside_thin_box_and_keeps_simple_box_regression(self):
        # 横置薄盒（模拟 v02 #19 009_gelatin_box: 89.2 x 30.1 x 73.0 mm, yaw=-70.3°）
        est_broad = SingleViewGeometryEstimate(
            valid=True, est_shape='cuboid',
            est_center_w=(1.053, 0.090, 0.5365),
            est_size_xyz=(0.0892, 0.0301, 0.0730),
            est_yaw_rad=math.radians(-70.3),
        )
        obs_broad = GraspObservationInput(
            target_points_w=np.empty((0, 3), dtype=np.float64),
            obstacle_points_w=np.empty((0, 3), dtype=np.float64),
            base_pose_w=(0.30, 0.05, 0.0),
            est_geometry=est_broad,
        )
        pa = make_grasp_generator('centered_analytical').generate(obs_broad)
        ev_a_broad = evaluate_proposals_four_stages(
            pa, obs_broad, adapter=self.adapter, planner=self.planner,
            validator=self.static_val, q_plan_start=self.q_home, k_plan_budget=16,
        )
        self.assertEqual(ev_a_broad.n_stage2_l1_pass, 0)
        self.assertEqual(ev_a_broad.n_stage3_plan_feasible, 0)
        pc = make_grasp_generator('offcenter_analytical').generate(obs_broad)
        self.assertGreater(len(pc), 0)
        ev_c = evaluate_proposals_four_stages(
            pc, obs_broad, adapter=self.adapter, planner=self.planner,
            validator=self.static_val, q_plan_start=self.q_home, k_plan_budget=64,
        )
        self.assertGreater(ev_c.n_stage3_plan_feasible, 0)

        # 简单内置纸盒回归（56 x 76 x 110 mm, yaw=0°）：A 与 C 均应稳定保留居中解且零退化
        est_simple = SingleViewGeometryEstimate(
            valid=True, est_shape='cuboid',
            est_center_w=(1.05, 0.0, 0.555),
            est_size_xyz=(0.056, 0.076, 0.110),
            est_yaw_rad=0.0,
        )
        obs_s = GraspObservationInput(
            target_points_w=np.empty((0, 3), dtype=np.float64),
            obstacle_points_w=np.empty((0, 3), dtype=np.float64),
            base_pose_w=(0.28, 0.0, 0.0),
            est_geometry=est_simple,
        )
        ev_a = evaluate_proposals_four_stages(
            make_grasp_generator('centered_analytical').generate(obs_s), obs_s,
            adapter=self.adapter, planner=self.planner, validator=self.static_val,
            q_plan_start=self.q_home, k_plan_budget=16,
        )
        ev_sc = evaluate_proposals_four_stages(
            make_grasp_generator('offcenter_analytical').generate(obs_s), obs_s,
            adapter=self.adapter, planner=self.planner, validator=self.static_val,
            q_plan_start=self.q_home, k_plan_budget=16,
        )
        self.assertGreater(ev_a.n_stage3_plan_feasible, 0)
        self.assertGreater(ev_sc.n_stage3_plan_feasible, 0)


if __name__ == '__main__':
    unittest.main()
