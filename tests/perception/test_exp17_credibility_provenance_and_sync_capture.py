"""exp17 定向单元测试：17A 距离场局部几何可信度、17B-3 溯源与新旧轨迹判定、17C-1 同步采集器。

纯 CPU、零 torch/Isaac/实机依赖，可在 `python3 -O -B -m unittest` 下独立复跑。
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.contracts.gripper_geometry import (
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_MIN_GAP_M,
    PARALLEL_FINGER_Q_MAX_M,
)
from mobile_manipulator.evaluation.offline_replay_safety_pipeline import (
    build_planning_input_provenance,
    evaluate_trajectory_provenance_match,
    load_replay_frame_readonly,
    run_single_scene_offline_replay,
)
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid, exact_aabb_sdf
from mobile_manipulator.perception.robot_body_filter import (
    GripperCaptureState,
    get_cached_robot_geometry_and_camera_extrinsic,
)
from mobile_manipulator.perception.sync_capture import (
    LEFT_FINGER_JOINT_NAME,
    RIGHT_FINGER_JOINT_NAME,
    SyncCaptureConfig,
    compute_gripper_metric_gap,
    save_synchronized_frame_npz,
    validate_synchronized_frame_bundle,
)
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PregraspSafetyVerifierConfig,
    STATUS_CONFIRMED_CONFLICT,
    STATUS_INPUT_INVALID,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_LIMITED_OFFLINE_PASS,
    audit_esdf_local_credibility,
    get_cached_sphere_model,
    verify_pregrasp_trajectory,
    verify_world_sphere_probes,
)
from mobile_manipulator.sim.frames import RGBDFrame


def _make_analytical_grid(
    *,
    center_w: tuple[float, float, float] = (1.05, 0.0, 0.55),
    shape_xyz: tuple[int, int, int] = (21, 21, 21),
    voxel_size_m: float = 0.010,
    box_center_w: tuple[float, float, float] = (1.05, 0.0, 0.45),
    box_size_xyz: tuple[float, float, float] = (0.40, 0.40, 0.10),
) -> UniformESDFGrid:
    nx, ny, nz = shape_xyz
    vs = float(voxel_size_m)
    xs = center_w[0] + (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * vs
    ys = center_w[1] + (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * vs
    zs = center_w[2] + (np.arange(nz, dtype=np.float64) - 0.5 * (nz - 1)) * vs
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
    pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    esdf = exact_aabb_sdf(pts, box_center_w, box_size_xyz).reshape(shape_xyz).astype(np.float32)
    obs = np.ones(shape_xyz, dtype=bool)
    return UniformESDFGrid(
        name='exact_analytical_control',
        esdf_m=esdf,
        observed_mask=obs,
        voxel_size_m=vs,
        center_pose_wxyz=(center_w[0], center_w[1], center_w[2], 1.0, 0.0, 0.0, 0.0),
        frame_id='world',
        backend_name='synthetic_analytical',
        backend_version='unit_test',
        data_source='exp17_unit_test',
        backend_known_mask=obs.copy(),
        camera_observed_mask=obs.copy(),
    )


def _make_free_workspace_grid(
    *,
    robot_body_mask_applied: bool = True,
    constant_esdf_m: float = 0.80,
) -> UniformESDFGrid:
    shape_xyz = (46, 42, 42)
    esdf = np.full(shape_xyz, float(constant_esdf_m), dtype=np.float32)
    obs = np.ones(shape_xyz, dtype=bool)
    return UniformESDFGrid(
        name='free_ws_filtered' if robot_body_mask_applied else 'free_ws_unfiltered',
        esdf_m=esdf,
        observed_mask=obs,
        voxel_size_m=0.030,
        center_pose_wxyz=(0.45, 0.0, 0.45, 1.0, 0.0, 0.0, 0.0),
        frame_id='world',
        backend_name='nvblox_torch_mapper',
        backend_version='unit_test',
        data_source='exp17_unit_test',
        backend_known_mask=obs.copy(),
        camera_observed_mask=obs.copy(),
        metadata={
            'robot_body_mask_applied': bool(robot_body_mask_applied),
            'robot_excluded_pixels_total': 183 if robot_body_mask_applied else 0,
            'esdf_max_distance_m': 2.0,
        },
    )


class TestExp17ADistanceCredibilityAndVerifier(unittest.TestCase):
    """17A：精确解析对照、自相矛盾距离对照、-2.0m 饱和截断与扫掠包络分离检验。"""

    def test_exact_analytical_control_vs_self_contradictory_distance_control(self) -> None:
        # 1) 精确解析对照：盒体顶面位于 z = 0.500 m，(10,10,5) 位于 z = 0.500 m (esdf=0), (10,10,6) 位于 z = 0.510 m (esdf=+10mm)
        g_exact = _make_analytical_grid(
            center_w=(1.05, 0.0, 0.55),
            shape_xyz=(21, 21, 21),
            voxel_size_m=0.010,
            box_center_w=(1.05, 0.0, 0.45),
            box_size_xyz=(0.40, 0.40, 0.10),
        )
        cred_exact = audit_esdf_local_credibility(g_exact, use_cache=False)
        self.assertEqual(cred_exact['summary']['n_locally_inconsistent_voxels'], 0)

        # z = 0.520 m 处 esdf = +20 mm：r = 8 mm 必为 LIMITED_OFFLINE_PASS 且净空精确 12.0 mm；
        # z = 0.505 m 处 esdf = +5 mm：r = 8 mm 必为 CONFIRMED_CONFLICT 且可信穿透 3.0 mm
        rows_exact = verify_world_sphere_probes(
            g_exact,
            [
                {'name': 'exact_free_20mm_r8', 'world_xyz': [1.05, 0.0, 0.520], 'radius_m': 0.008},
                {'name': 'exact_hit_5mm_r8', 'world_xyz': [1.05, 0.0, 0.505], 'radius_m': 0.008},
            ],
        )
        self.assertEqual(rows_exact[0]['independent_status'], STATUS_LIMITED_OFFLINE_PASS)
        self.assertTrue(rows_exact[0]['allow_pass'])
        self.assertAlmostEqual(rows_exact[0]['vol_free_clearance_mm'], 12.0, places=2)
        self.assertFalse(rows_exact[0]['vol_map_inconsistent'])

        self.assertEqual(rows_exact[1]['independent_status'], STATUS_CONFIRMED_CONFLICT)
        self.assertTrue(rows_exact[1]['vol_direct_overlap'])
        self.assertTrue(rows_exact[1]['vol_metric_penetration_trusted'])
        self.assertAlmostEqual(rows_exact[1]['vol_penetration_mm'], 3.0, places=2)

        # 2) 自相矛盾距离对照（复现 Codex B2 反例）：
        #    (10,10,10) 设为 +22.36 mm，相邻 (10,10,9) 设为 -20.0 mm；
        #    另将 (3,3,3) 设为 -2.0 m（nvblox 截断上限饱和负值）紧邻 (4,3,3) = -0.01 m
        esdf_bad = np.full((21, 21, 21), 0.15, dtype=np.float32)
        esdf_bad[10, 10, 10] = 0.022361
        esdf_bad[10, 10, 9] = -0.020000
        esdf_bad[3, 3, 3] = -2.000000
        esdf_bad[4, 3, 3] = -0.010000
        obs = np.ones((21, 21, 21), dtype=bool)
        g_bad = UniformESDFGrid(
            name='self_contradictory_control',
            esdf_m=esdf_bad,
            observed_mask=obs,
            voxel_size_m=0.010,
            center_pose_wxyz=(1.05, 0.0, 0.55, 1.0, 0.0, 0.0, 0.0),
            frame_id='world',
            backend_name='nvblox_torch_mapper',
            backend_version='unit_test',
            data_source='exp17_unit_test',
            backend_known_mask=obs.copy(),
            camera_observed_mask=obs.copy(),
            metadata={'esdf_max_distance_m': 2.0},
        )
        centers = g_bad.voxel_centers_in_frame()
        rows_bad = verify_world_sphere_probes(
            g_bad,
            [
                {'name': 'codex_contradict_pos_r8', 'world_xyz': centers[10, 10, 10].tolist(), 'radius_m': 0.008},
                {'name': 'codex_saturated_m2_r8', 'world_xyz': centers[3, 3, 3].tolist(), 'radius_m': 0.008},
            ],
        )
        # 矛盾正值体素绝不得报 vol_known_free=True 或把 14.36 mm 写作可靠净空下界！
        r_pos = rows_bad[0]
        self.assertEqual(r_pos['independent_status'], STATUS_INSUFFICIENT_EVIDENCE)
        self.assertFalse(r_pos['allow_pass'])
        self.assertFalse(r_pos['vol_known_free'])
        self.assertTrue(r_pos['vol_map_inconsistent'])
        self.assertIsNone(r_pos['vol_free_clearance_mm'])
        self.assertAlmostEqual(r_pos['raw_center_clearance_unverified_mm'], 14.361, places=2)
        self.assertAlmostEqual(r_pos['vol_conservative_nonpos_clearance_ub_mm'], 2.0, places=2)

        # -2.0 m 饱和负体素必须拦截为直接交叠，但绝不把 -2.0 m 宣称为 2 m 物理穿透！
        r_neg = rows_bad[1]
        self.assertEqual(r_neg['independent_status'], STATUS_CONFIRMED_CONFLICT)
        self.assertIn(STATUS_INSUFFICIENT_EVIDENCE, r_neg['issue_categories'])
        self.assertTrue(r_neg['vol_direct_overlap'])
        self.assertTrue(r_neg['vol_has_saturated_cap_voxel'])
        self.assertFalse(r_neg['vol_metric_penetration_trusted'])
        self.assertIsNone(r_neg['vol_penetration_mm'])
        self.assertAlmostEqual(r_neg['vol_voxel_center_inside_raw_sphere_mm'], 8.0, places=2)

    def test_swept_envelope_only_risk_separated_from_direct_overlap(self) -> None:
        bp = (0.28, 0.0, 0.0)
        q0 = np.deg2rad(np.array([-1.0, -35.0, -65.0, 0.0, 85.0, 0.0], dtype=np.float64))
        q1 = np.deg2rad(np.array([+1.0, -35.0, -65.0, 0.0, 85.0, 0.0], dtype=np.float64))
        q_mid = 0.5 * (q0 + q1)
        model = get_cached_sphere_model()
        sph0, _ = model.compute_world_spheres(q0, bp, 0.060)
        sph1, _ = model.compute_world_spheres(q1, bp, 0.060)
        sphm, _ = model.compute_world_spheres(q_mid, bp, 0.060)

        # 选取全 170 球中最高点（z + r 最大）且有足够扫掠步长的球体，在其正上方 +Z 放薄障碍，
        # 确保没有任何其他连杆球体碰触障碍，同时该球在 q0/q_mid/q1 真实构型均无直接交叠，
        # 仅在扫掠包络 r_raw + pad_m 膨胀后才触碰障碍！
        z_top = np.maximum(np.maximum(sph0[:, 2], sph1[:, 2]), sphm[:, 2]) + sphm[:, 3]
        pads_all = np.maximum(
            np.linalg.norm(sphm[:, :3] - sph0[:, :3], axis=1),
            np.linalg.norm(sphm[:, :3] - sph1[:, :3], axis=1),
        )
        # 取顶部球（或沿 +X 最前伸指尖球）
        x_front = np.maximum(np.maximum(sph0[:, 0], sph1[:, 0]), sphm[:, 0]) + sphm[:, 3]
        k_pick = int(np.argmax(x_front))
        cm = sphm[k_pick, :3]
        r_raw = float(sphm[k_pick, 3])
        pad_m = float(pads_all[k_pick])
        self.assertGreater(pad_m, 0.004)  # 保证 pad 足够大以构造“仅包络相交”反例

        # 在最前伸球体正前方 +X 放置障碍，使障碍前表面位于 x_max_all + 0.5 * pad_m
        # 确保全部 170 球在 q0/q_mid/q1 真实构型下均严格无直接交叠，但 k_pick 的扫掠包络触碰障碍！
        max_x_surface_all = float(np.max(x_front))
        box_half_x = 0.015
        obs_center = (max_x_surface_all + 0.45 * pad_m + box_half_x, float(cm[1]), float(cm[2]))

        shape_xyz = (60, 56, 56)
        vs = 0.025
        center_w = (0.45, 0.0, 0.45)
        nx, ny, nz = shape_xyz
        xs = center_w[0] + (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * vs
        ys = center_w[1] + (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * vs
        zs = center_w[2] + (np.arange(nz, dtype=np.float64) - 0.5 * (nz - 1)) * vs
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
        pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
        esdf = exact_aabb_sdf(pts, obs_center, (2.0 * box_half_x, 0.05, 0.05)).reshape(shape_xyz).astype(np.float32)
        obs = np.ones(shape_xyz, dtype=bool)
        g_swp = UniformESDFGrid(
            name='swept_only_control',
            esdf_m=esdf,
            observed_mask=obs,
            voxel_size_m=vs,
            center_pose_wxyz=(center_w[0], center_w[1], center_w[2], 1.0, 0.0, 0.0, 0.0),
            frame_id='world',
            backend_name='synthetic_analytical',
            backend_version='unit_test',
            data_source='exp17_unit_test',
            backend_known_mask=obs.copy(),
            camera_observed_mask=obs.copy(),
        )
        T_proxy = np.eye(4, dtype=np.float64)
        T_proxy[:3, 3] = np.array([1.05, 0.0, 0.55], dtype=np.float64)
        proxy = {'shape': 'cuboid', 'size_xyz': [0.06, 0.06, 0.08], 'world_pose_4x4': T_proxy.tolist()}

        # 关闭细步细分使单段步长保留 pad_m > 4mm，但开启扫掠包络
        ver = verify_pregrasp_trajectory(
            q_traj_rad=np.vstack([q0, q1]),
            base_pose_w=bp,
            pregrasp_opening_m=0.060,
            esdf_grid=g_swp,
            static_fixture_shapes=[],
            predicted_target_proxy=proxy,
            q_start_expected_rad=q0,
            config=PregraspSafetyVerifierConfig(
                enable_continuous_subdivision=False,
                apply_swept_half_step_pad=True,
            ),
        )
        # 必须拦截为 INSUFFICIENT_EVIDENCE（包络风险），既不误放、也不冒充直接确认碰撞！
        self.assertEqual(ver['overall_status'], STATUS_INSUFFICIENT_EVIDENCE)
        self.assertFalse(ver['allow_offline_pregrasp_pass'])
        self.assertEqual(ver['conflicts_summary']['esdf_confirmed_collision_spheres'], 0)
        self.assertGreater(ver['evidence_gaps_summary']['spheres_with_swept_envelope_only_risk'], 0)
        self.assertIn('swept_envelope_only_risk', ver['evidence_subcategories'])
        self.assertIsNotNone(ver['first_swept_envelope_risk'])
        self.assertGreaterEqual(ver['trajectory_and_sampling']['max_linear_vs_fk_midpoint_error_mm'], 0.0)


class TestExp17BProvenanceAndFreshnessMatching(unittest.TestCase):
    """17B-3：过滤图新规划不误判陈旧、旧轨迹换图不得冒充、同点数不同内容等六类错配必拦。"""

    def test_fresh_filtered_replan_vs_historical_swap_and_mismatch_interceptions(self) -> None:
        bp = (0.28, 0.0, 0.0)
        q0 = np.deg2rad(np.array([-10.0, -35.0, -65.0, 0.0, 85.0, 0.0], dtype=np.float64))
        q1 = np.deg2rad(np.array([+10.0, -35.0, -65.0, 0.0, 85.0, 0.0], dtype=np.float64))
        val, T_l6_opt = get_cached_robot_geometry_and_camera_extrinsic()
        T_wo = val.link6_world_pose(bp, q0) @ T_l6_opt
        K = np.array([[610.5065, 0.0, 320.0], [0.0, 610.5065, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        H, W = 64, 64
        depth = np.full((H, W), 0.50, dtype=np.float32)
        vd = np.ones((H, W), dtype=bool)
        pmask = np.zeros((H, W), dtype=bool)
        pmask[20:40, 20:40] = True
        pmeta = {
            'frame_id': 'f_c06',
            'target_class': 'mug',
            'match_mode': 'broad',
            'backend': 'yoloe_text_seg',
            'target_found': True,
            'match_status': 'detected_single',
            'n_dedup_matched': 1,
        }
        frame_dict = {
            'file_path': '/tmp/syn_f_c06.npz',
            'file_sha256': 'a' * 64,
            'view_name': 'SV_front_mid',
            'frame_id': 'f_c06',
            'rgb': np.zeros((H, W, 3), dtype=np.uint8),
            'depth_m': depth,
            'valid_depth': vd,
            'K': K,
            'T_world_optical': T_wo,
            'q_view_actual': q0.copy(),
            'base_pose_w': bp,
            'base_pose_key_in_npz': 'actual_base_pose_w',
            'joint_names': list(ARM_CONTROL_CFG.joint_names),
            'sample_timestamp_sim_s': 1.25,
            'has_measured_gripper_field_in_npz': True,
        }
        pred_dict = {
            'exists': True,
            'file_path': '/tmp/syn_pred_c06.npz',
            'file_sha256': 'b' * 64,
            'pred_target_mask': pmask,
            'pred_meta': pmeta,
            'aux_record': None,
        }
        T_proxy = np.eye(4, dtype=np.float64)
        T_proxy[:3, 3] = np.array([1.05, 0.0, 0.55], dtype=np.float64)
        proxy = {'shape': 'cuboid', 'size_xyz': [0.06, 0.06, 0.08], 'world_pose_4x4': T_proxy.tolist()}
        g_filt = _make_free_workspace_grid(robot_body_mask_applied=True)
        gstate = GripperCaptureState(source='measured', opening_m=PARALLEL_FINGER_MAX_GAP_M)

        # 先运行一次无轨迹回放，拿到当前帧的真实目标点云与绑定报告以构造匹配的“新规划溯源”
        base_run = run_single_scene_offline_replay(
            scene_id='exp17b_unit',
            target_class='mug',
            expected_match_mode='broad',
            frame_inputs=[{'frame': frame_dict, 'prediction': pred_dict}],
            static_fixture_shapes=[],
            floor_z_m=0.0,
            gripper_state=gstate,
            esdf_maps={'b2_filt': g_filt},
            predicted_target_proxy=proxy,
            trajectories_to_verify=[],
        )
        self.assertTrue(base_run['perception_passed_any'])
        t_pts_actual = base_run['_runtime_artifacts'][0]['validation']['target_points_w']
        self.assertGreater(len(t_pts_actual), 100)

        eef_pre = np.array([0.80, 0.0, 0.60], dtype=np.float64)
        eef_R = np.eye(3, dtype=np.float64)
        fresh_prov = build_planning_input_provenance(
            frame_reports=base_run['per_frame'],
            latest_frame=frame_dict,
            gripper_state=gstate,
            target_points_w=t_pts_actual,
            predicted_target_proxy=proxy,
            map_meta=base_run['maps_meta']['b2_filt'],
            candidate_id='0038',
            candidate_source_method='edgegrasp_std',
            eef_pregrasp_pos_w=eef_pre,
            eef_R_w=eef_R,
            pregrasp_opening_m=0.060,
            generation_role='fresh_replan',
        )
        self.assertEqual(len(fresh_prov['robot_confirmed_mask_sha256s'][0]), 64)
        self.assertEqual(len(fresh_prov['robot_ambiguous_mask_sha256s'][0]), 64)
        traj_fresh = {
            'file_path': '/tmp/fresh.npz',
            'file_sha256': 'c' * 64,
            'q_traj_rad': np.vstack([q0, q1]),
            'q_start_rad': q0.copy(),
            'base_pose_w': bp,
            'eef_pregrasp_pos_w': eef_pre,
            'eef_R_w': eef_R,
            'pregrasp_opening_m': 0.060,
            'planner_success': True,
            'provenance': fresh_prov,
        }
        # 历史旧轨迹（无 provenance），即使在自由图上独立核验通过也不得冒充新规划！
        traj_hist = dict(traj_fresh, file_path='/tmp/hist.npz', provenance=None)
        # 起点只与轨迹自身一致但与当前帧不一致的旧轨迹！
        q0_other = q0.copy()
        q0_other[0] += 0.15
        traj_wrong_start = dict(
            traj_fresh,
            file_path='/tmp/wrong_start.npz',
            q_traj_rad=np.vstack([q0_other, q1]),
            q_start_rad=q0_other.copy(),
        )

        res = run_single_scene_offline_replay(
            scene_id='exp17b_unit',
            target_class='mug',
            expected_match_mode='broad',
            frame_inputs=[{'frame': frame_dict, 'prediction': pred_dict}],
            static_fixture_shapes=[],
            floor_z_m=0.0,
            gripper_state=gstate,
            esdf_maps={'b2_filt': g_filt},
            predicted_target_proxy=proxy,
            trajectories_to_verify=[
                {'trajectory_id': 'fresh_on_filtered', 'map_key': 'b2_filt', 'trajectory': traj_fresh},
                {'trajectory_id': 'hist_swapped_on_filtered', 'map_key': 'b2_filt', 'trajectory': traj_hist},
                {'trajectory_id': 'wrong_start_self_consistent', 'map_key': 'b2_filt', 'trajectory': traj_wrong_start},
            ],
        )
        r_fresh, r_hist, r_wstart = res['trajectories']

        # 1) 过滤后新图上生成的匹配新轨迹：绝不因过滤开启而被误判陈旧！
        self.assertTrue(r_fresh['map_robot_body_mask_applied'])
        self.assertTrue(r_fresh['planner_success'])
        self.assertEqual(r_fresh['independent_verification_status'], STATUS_LIMITED_OFFLINE_PASS)
        self.assertTrue(r_fresh['data_matched'])
        self.assertTrue(r_fresh['eligible_as_fresh_replan'])
        self.assertFalse(r_fresh['trajectory_requires_regeneration'])

        # 2) 旧轨迹换图：独立核验虽为 LIMITED_OFFLINE_PASS，但 data_matched=False，严禁冒充新规划！
        self.assertEqual(r_hist['independent_verification_status'], STATUS_LIMITED_OFFLINE_PASS)
        self.assertFalse(r_hist['data_matched'])
        self.assertTrue(r_hist['is_historical_comparison_only'])
        self.assertFalse(r_hist['eligible_as_fresh_replan'])

        # 3) 轨迹自存起点与轨迹首点一致、但与当前帧 q_view_actual 不一致：必须双拦截！
        self.assertEqual(r_wstart['independent_verification_status'], STATUS_INPUT_INVALID)
        self.assertFalse(r_wstart['data_matched'])
        self.assertTrue(any('start_q_mismatch_vs_current_frame' in r for r in r_wstart['provenance_match']['mismatch_reasons']))

        # 4) 同点数不同内容、错站位、错目标代理、错帧、错地图版本逐一拦截
        pts_same_count_diff_content = t_pts_actual.copy()
        pts_same_count_diff_content[0, 0] += 0.025
        prov_diff_pts = build_planning_input_provenance(
            frame_reports=base_run['per_frame'],
            latest_frame=frame_dict,
            gripper_state=gstate,
            target_points_w=pts_same_count_diff_content,
            predicted_target_proxy=proxy,
            map_meta=base_run['maps_meta']['b2_filt'],
            candidate_id='0038',
            eef_pregrasp_pos_w=eef_pre,
            eef_R_w=eef_R,
            pregrasp_opening_m=0.060,
        )
        m_diff_pts = evaluate_trajectory_provenance_match(
            current_provenance=fresh_prov,
            trajectory_provenance=prov_diff_pts,
            trajectory_data=traj_fresh,
            current_frame=frame_dict,
        )
        self.assertFalse(m_diff_pts['data_matched'])
        self.assertIn('target_points_content_mismatch_same_count', m_diff_pts['mismatch_reasons'])

        # 错站位、错代理、错帧、错地图版本
        for field_name, bad_val, expected_tok in (
            ('predicted_target_proxy_sha256', 'deadbeef', 'predicted_target_proxy_sha256_mismatch'),
            ('observation_frame_ids', ['other_frame'], 'observation_frame_ids_mismatch'),
            ('esdf_map_version_hash', '0000000000000000', 'esdf_map_version_hash_mismatch'),
        ):
            bad_prov = dict(fresh_prov)
            bad_prov[field_name] = bad_val
            mm = evaluate_trajectory_provenance_match(
                current_provenance=fresh_prov,
                trajectory_provenance=bad_prov,
                trajectory_data=traj_fresh,
                current_frame=frame_dict,
            )
            self.assertFalse(mm['data_matched'])
            self.assertTrue(any(expected_tok in r for r in mm['mismatch_reasons']), mm['mismatch_reasons'])

        traj_wrong_bp = dict(traj_fresh, base_pose_w=(0.35, 0.0, 0.0))
        mm_bp = evaluate_trajectory_provenance_match(
            current_provenance=fresh_prov,
            trajectory_provenance=fresh_prov,
            trajectory_data=traj_wrong_bp,
            current_frame=frame_dict,
        )
        self.assertFalse(mm_bp['data_matched'])
        self.assertTrue(any('base_pose_mismatch_vs_current_frame' in r for r in mm_bp['mismatch_reasons']))


class TestExp17CSynchronizedCapture(unittest.TestCase):
    """17C-1：同步采集器正常通过、双指实测 vs 单指估计区分，以及六类必拦同步异常。"""

    def _make_valid_sync_inputs(self, *, frame_id: int = 10, step: int = 120, gen: int = 1, q_arm=None):
        bp = (0.28, 0.0, 0.0)
        q = np.array([0.0361, -0.4475, -0.6146, 0.1031, -0.3641, -0.0911], dtype=np.float64) if q_arm is None else np.asarray(q_arm, dtype=np.float64)
        val, T_l6_opt = get_cached_robot_geometry_and_camera_extrinsic()
        T_w_l6 = val.link6_world_pose(bp, q)
        T_wo = T_w_l6 @ T_l6_opt
        poses = val._robot_body_poses(bp, q, finger_gap_m=PARALLEL_FINGER_MAX_GAP_M)
        K = np.array([[610.5065, 0.0, 320.0], [0.0, 610.5065, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dt = 1.0 / 120.0
        ts = step * dt
        frame = RGBDFrame(
            rgb=np.zeros((32, 32, 3), dtype=np.uint8),
            depth_m=np.full((32, 32), 0.45, dtype=np.float32),
            valid_depth=np.ones((32, 32), dtype=bool),
            K=K,
            T_world_optical=T_wo,
            timestamp_sim_s=ts,
            frame_id=frame_id,
            reset_generation=gen,
            camera_epoch=1,
            robot_q_at_capture=q.copy(),
        )
        q_xyzw = Rotation.from_euler('z', bp[2]).as_quat()
        state = {
            'timestamp_sim_s': ts,
            'reset_generation': gen,
            'valid': True,
            'ready': True,
            'arm_joint_names': list(ARM_CONTROL_CFG.joint_names),
            'arm_q': q.tolist(),
            'arm_qd': [0.0] * 6,
            'base_position_world_m': [bp[0], bp[1], 0.03],
            'base_quaternion_wxyz': [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])],
            'gripper_target': 1.0,
            'gripper_actual': 1.0,  # 归一化反馈，绝非米值！
            'joint_names': [*ARM_CONTROL_CFG.joint_names, LEFT_FINGER_JOINT_NAME, RIGHT_FINGER_JOINT_NAME],
            'joint_position': [*q.tolist(), PARALLEL_FINGER_Q_MAX_M, PARALLEL_FINGER_Q_MAX_M],
            'contact_safety': {'state': 'NORMAL'},
        }
        return frame, state, step, poses

    def test_valid_sync_capture_dual_finger_and_npz_roundtrip(self) -> None:
        frame, state, step, poses = self._make_valid_sync_inputs()
        bundle = validate_synchronized_frame_bundle(
            frame=frame,
            robot_state=state,
            read_step=step,
            body_poses_world=poses,
        )
        self.assertTrue(bundle['sync_verified'], bundle['sync_errors'])
        self.assertTrue(bundle['eligible_as_trusted_planning_start'], bundle['planning_start_blockers'])
        self.assertFalse(bundle['eligible_for_physical_submission'])
        gm = bundle['sync_meta']['gripper_measurement']
        self.assertEqual(gm['opening_measurement_mode'], 'dual_finger_measured_joints_and_body_geom')
        self.assertTrue(gm['is_dual_finger_measured'])
        self.assertAlmostEqual(gm['gripper_raw_feedback_normalized'], 1.0, places=5)
        self.assertAlmostEqual(gm['gripper_opening_m'], PARALLEL_FINGER_MAX_GAP_M, places=5)
        self.assertAlmostEqual(gm['body_geom_vs_dual_joint_err_mm'], 0.0, places=3)
        self.assertEqual(bundle['gripper_capture_state'].source, 'measured')

        # NPZ 落盘再读回验证
        with tempfile.TemporaryDirectory() as td:
            p = save_synchronized_frame_npz(bundle, Path(td) / 'sync_frame.npz')
            loaded = load_replay_frame_readonly(p, view_name='SV_front_mid', frame_id='sync_0')
            self.assertTrue(loaded['has_measured_gripper_field_in_npz'])
            self.assertAlmostEqual(loaded['measured_gripper_opening_m'], PARALLEL_FINGER_MAX_GAP_M, places=5)
            self.assertEqual(loaded['base_pose_key_in_npz'], 'actual_base_pose_w')
            self.assertAlmostEqual(loaded['sample_timestamp_sim_s'], frame.timestamp_sim_s, places=5)

    def test_single_driver_not_mislabeled_as_dual_measured_and_q_home_blocked(self) -> None:
        # 1) 缺少右指关节时只能标为单指估计，绝不能写成双指实测
        g_single = compute_gripper_metric_gap(
            gripper_raw_feedback_normalized=0.5,
            joint_names=[LEFT_FINGER_JOINT_NAME],
            joint_positions=[0.5 * PARALLEL_FINGER_Q_MAX_M],
        )
        self.assertEqual(g_single['opening_measurement_mode'], 'single_driver_normalized_estimate')
        self.assertFalse(g_single['is_dual_finger_measured'])
        self.assertAlmostEqual(g_single['gripper_opening_m'], 0.045, places=5)

        # 2) 默认折叠 q_home 虽可同步，但因 J2/J3 超舒适限位禁止作为可信规划起点！
        frame_h, state_h, step_h, poses_h = self._make_valid_sync_inputs(q_arm=ARM_CONTROL_CFG.initial_joint_pos)
        b_home = validate_synchronized_frame_bundle(
            frame=frame_h, robot_state=state_h, read_step=step_h, body_poses_world=poses_h,
        )
        self.assertTrue(b_home['sync_verified'])
        self.assertFalse(b_home['eligible_as_trusted_planning_start'])
        self.assertEqual(b_home['sync_meta']['comfort_limit_check']['violated_joints_1based'], [2, 3])

    def test_all_six_sync_failure_modes_rejected(self) -> None:
        frame0, state0, step0, poses0 = self._make_valid_sync_inputs(frame_id=10, step=120, gen=1)
        b0 = validate_synchronized_frame_bundle(frame=frame0, robot_state=state0, read_step=step0, body_poses_world=poses0)
        self.assertTrue(b0['sync_verified'])

        # 1) 旧帧（重复 key）
        b_stale = validate_synchronized_frame_bundle(
            frame=frame0, robot_state=state0, read_step=step0, prev_frame_meta=b0['sync_meta'],
        )
        self.assertFalse(b_stale['sync_verified'])
        self.assertFalse(b_stale['eligible_as_trusted_planning_start'])
        self.assertTrue(any('stale_duplicate_frame_key' in e for e in b_stale['sync_errors']))

        # 2) 跨复位（frame.reset_generation != state['reset_generation']）
        state_xreset = dict(state0, reset_generation=2)
        b_xreset = validate_synchronized_frame_bundle(frame=frame0, robot_state=state_xreset, read_step=step0)
        self.assertFalse(b_xreset['sync_verified'])
        self.assertTrue(any('cross_reset_generation_mismatch' in e for e in b_xreset['sync_errors']))

        # 3) 缺字段
        state_missing = dict(state0)
        state_missing.pop('gripper_actual')
        b_missing = validate_synchronized_frame_bundle(frame=frame0, robot_state=state_missing, read_step=step0)
        self.assertFalse(b_missing['sync_verified'])
        self.assertTrue(any('missing_robot_state_field' in e for e in b_missing['sync_errors']))

        # 4) 单位混淆（把米值 0.088 误写进 normalized，或把归一化 1.0 误作米制 override，或毫米深度）
        state_unit_g = dict(state0, gripper_actual=0.088)
        b_unit_g = validate_synchronized_frame_bundle(frame=frame0, robot_state=state_unit_g, read_step=step0)
        self.assertFalse(b_unit_g['sync_verified'])
        self.assertTrue(any('gripper_unit_confusion' in e for e in b_unit_g['sync_errors']))

        b_unit_ov = validate_synchronized_frame_bundle(
            frame=frame0, robot_state=state0, read_step=step0, explicit_opening_m_override=1.0,
        )
        self.assertFalse(b_unit_ov['sync_verified'])
        self.assertTrue(any('gripper_unit_confusion_override_opening_m' in e for e in b_unit_ov['sync_errors']))

        frame_mm = replace(frame0, depth_m=frame0.depth_m * 1000.0)
        b_unit_d = validate_synchronized_frame_bundle(frame=frame_mm, robot_state=state0, read_step=step0)
        self.assertFalse(b_unit_d['sync_verified'])
        self.assertTrue(any('depth_unit_confusion' in e for e in b_unit_d['sync_errors']))

        # 5) 延迟一步（dt = 1/120 s）
        state_lag = dict(state0, timestamp_sim_s=state0['timestamp_sim_s'] + (1.0 / 120.0))
        b_lag = validate_synchronized_frame_bundle(frame=frame0, robot_state=state_lag, read_step=step0 + 1)
        self.assertFalse(b_lag['sync_verified'])
        self.assertTrue(any('timestamp_sample_read_lag' in e for e in b_lag['sync_errors']))

        # 6) 姿态不一致（底盘位置偏移 20 mm，模拟 exp16 occ_bottle 名义底盘漂移）
        state_drift = dict(state0, base_position_world_m=[0.30, 0.0, 0.03])
        b_drift = validate_synchronized_frame_bundle(frame=frame0, robot_state=state_drift, read_step=step0)
        self.assertFalse(b_drift['sync_verified'])
        self.assertTrue(any('camera_kinematics_pose_mismatch' in e for e in b_drift['sync_errors']))


if __name__ == '__main__':
    unittest.main()
