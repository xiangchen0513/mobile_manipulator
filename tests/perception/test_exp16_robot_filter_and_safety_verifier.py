"""exp16 定向单元测试：16A 机器人本体过滤、16B 预抓轨迹独立安全核验与 16C 统一离线回放。

纯 CPU、无 torch/Isaac/实机依赖，可在 `python3 -O -B -m unittest` 下独立复跑。
"""
from __future__ import annotations

import unittest

import numpy as np

from mobile_manipulator.contracts.gripper_geometry import (
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_MIN_GAP_M,
)
from mobile_manipulator.perception.mappers.esdf_grid import (
    UniformESDFGrid,
    exact_aabb_sdf,
    update_frustum_evidence_masks,
)
from mobile_manipulator.perception.robot_body_filter import (
    GripperCaptureState,
    RobotBodyFilterConfig,
    filter_robot_body_depth,
    get_cached_robot_geometry_and_camera_extrinsic,
    render_robot_and_world_boxes_synthetic_depth,
)
from mobile_manipulator.perception.segmenters.base import (
    validate_and_bind_frame_perception,
    verify_bound_frame_decision,
)
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PregraspSafetyVerifierConfig,
    STATUS_CONFIRMED_CONFLICT,
    STATUS_INPUT_INVALID,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_LIMITED_OFFLINE_PASS,
    get_cached_sphere_model,
    verify_pregrasp_trajectory,
    verify_world_sphere_probes,
)


def _sample_camera_setup() -> dict:
    base_pose_w = (0.28, 0.0, 0.0)
    q_arm = np.deg2rad(np.array([2.0, -25.0, -35.0, 6.0, -20.0, -5.0], dtype=np.float64))
    val, T_l6_opt = get_cached_robot_geometry_and_camera_extrinsic()
    T_w_l6 = val.link6_world_pose(base_pose_w, q_arm)
    T_wo = T_w_l6 @ T_l6_opt
    K = np.array([[610.5065, 0.0, 320.0], [0.0, 610.5065, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return {
        'base_pose_w': base_pose_w,
        'q_arm': q_arm,
        'T_wo': T_wo,
        'K': K,
        'hw': (480, 640),
    }


def _make_full_workspace_free_grid(
    *,
    center_w: tuple[float, float, float] = (0.45, 0.0, 0.45),
    shape_xyz: tuple[int, int, int] = (50, 44, 44),
    voxel_size_m: float = 0.030,
    obstacle_box: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    unknown_box: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    unknown_fill_value_m: float = 10.0,
) -> UniformESDFGrid:
    """构造覆盖全机械臂工作空间的解析 ESDF 网格（用于 16B 最小正例与 3 类对照基准）。"""
    nx, ny, nz = shape_xyz
    vs = float(voxel_size_m)
    xs = center_w[0] + (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * vs
    ys = center_w[1] + (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * vs
    zs = center_w[2] + (np.arange(nz, dtype=np.float64) - 0.5 * (nz - 1)) * vs
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
    pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

    if obstacle_box is not None:
        esdf = exact_aabb_sdf(pts, obstacle_box[0], obstacle_box[1]).reshape(shape_xyz).astype(np.float32)
    else:
        esdf = np.full(shape_xyz, 0.80, dtype=np.float32)

    obs = np.ones(shape_xyz, dtype=bool)
    if unknown_box is not None:
        u_sdf = exact_aabb_sdf(pts, unknown_box[0], unknown_box[1]).reshape(shape_xyz)
        unk_mask = u_sdf <= 0.0
        obs[unk_mask] = False
        esdf[unk_mask] = float(unknown_fill_value_m)

    return UniformESDFGrid(
        name='unit_test_esdf',
        esdf_m=esdf,
        observed_mask=obs,
        voxel_size_m=vs,
        center_pose_wxyz=(center_w[0], center_w[1], center_w[2], 1.0, 0.0, 0.0, 0.0),
        frame_id='world',
        unknown_policy='common_backend_and_camera_frustum_mask',
        unknown_fill_value_m=float(unknown_fill_value_m),
        backend_name='synthetic_analytical',
        backend_version='unit_test',
        data_source='exp16_unit_test',
        backend_known_mask=obs.copy(),
        camera_observed_mask=obs.copy(),
        camera_free_mask=obs & (esdf > 0.015),
        camera_surface_band_mask=obs & (esdf <= 0.015),
    )


class TestExp16ARobotBodyFilter(unittest.TestCase):
    """16A 机器人本体过滤解析对照与绑定测试。"""

    def test_camera_housing_skipped_and_pure_robot_filtered(self) -> None:
        setup = _sample_camera_setup()
        syn = render_robot_and_world_boxes_synthetic_depth(
            base_pose_w=setup['base_pose_w'],
            q_arm_rad=setup['q_arm'],
            T_world_optical=setup['T_wo'],
            K=setup['K'],
            image_hw=setup['hw'],
            finger_gap_m=PARALLEL_FINGER_MAX_GAP_M,
        )
        self.assertGreater(int(syn['gt_robot_mask'].sum()), 1000)
        res = filter_robot_body_depth(
            depth_m=syn['depth_m'],
            valid_depth=syn['valid_depth'],
            K=setup['K'],
            T_world_optical=setup['T_wo'],
            base_pose_w=setup['base_pose_w'],
            q_arm_rad=setup['q_arm'],
            gripper_state=GripperCaptureState(source='measured', opening_m=PARALLEL_FINGER_MAX_GAP_M),
        )
        # 含相机原点的 link6 合并碰撞盒必须被跳过，绝不把全图投满
        skipped_paths = [r['path'] for r in res['summary']['skipped_camera_housing_boxes']]
        self.assertIn('/World/Robot/xarm_link6/collisions', skipped_paths)
        self.assertTrue(res['summary']['pose_sync']['pose_sync_ok'])
        self.assertTrue(np.array_equal(res['robot_confirmed_mask'], syn['gt_robot_mask']))
        self.assertEqual(res['summary']['n_ambiguous_robot_pixels'], 0)
        self.assertAlmostEqual(res['summary']['confirmed_depth_residual_mm']['median_mm'], 0.0, places=3)

    def test_closer_occluder_preserved_and_behind_robot_not_marked_free(self) -> None:
        setup = _sample_camera_setup()
        # 在右指尖前方放置一个更近的障碍块（z_c ≈ 0.095 m，比右指前表面 0.132 m 近 ~37 mm）
        T_wo = setup['T_wo']
        front_pt_c = np.array([-0.032, 0.040, 0.095], dtype=np.float64)
        front_pt_w = T_wo[:3, :3] @ front_pt_c + T_wo[:3, 3]
        # 同时在右指后方放一堵远景墙（z_c ≈ 0.45 m）
        back_pt_c = np.array([0.0, 0.0, 0.45], dtype=np.float64)
        back_pt_w = T_wo[:3, :3] @ back_pt_c + T_wo[:3, 3]

        syn = render_robot_and_world_boxes_synthetic_depth(
            base_pose_w=setup['base_pose_w'],
            q_arm_rad=setup['q_arm'],
            T_world_optical=T_wo,
            K=setup['K'],
            image_hw=setup['hw'],
            finger_gap_m=PARALLEL_FINGER_MAX_GAP_M,
            world_boxes=[
                {'name': 'front_occluder', 'label': 'front_occ', 'center_w': front_pt_w, 'size_xyz': (0.025, 0.025, 0.012), 'R_w': T_wo[:3, :3]},
                {'name': 'back_wall', 'label': 'back_wall', 'center_w': back_pt_w, 'size_xyz': (0.80, 0.80, 0.02), 'R_w': T_wo[:3, :3]},
            ],
        )
        gt_front = syn['gt_label_masks']['front_occ']
        gt_robot = syn['gt_robot_mask']
        self.assertGreater(int(gt_front.sum()), 20)
        self.assertGreater(int(gt_robot.sum()), 100)

        res = filter_robot_body_depth(
            depth_m=syn['depth_m'],
            valid_depth=syn['valid_depth'],
            K=setup['K'],
            T_world_optical=T_wo,
            base_pose_w=setup['base_pose_w'],
            q_arm_rad=setup['q_arm'],
            gripper_state=GripperCaptureState(source='measured', opening_m=PARALLEL_FINGER_MAX_GAP_M),
        )
        # 更近遮挡物像素绝不能被本体过滤删除
        self.assertEqual(int((res['robot_confirmed_mask'] & gt_front).sum()), 0)
        self.assertGreater(int((res['foreground_in_front_of_robot_mask'] & gt_front).sum()), 0)
        # 机器人像素被准确排除，且后方阴影体素在视锥更新中绝不标为已知空闲
        self.assertEqual(int((res['robot_confirmed_mask'] & gt_robot).sum()), int(gt_robot.sum()))
        ry, rx = np.nonzero(gt_robot)
        mid_k = len(ry) // 2
        u_s, v_s = float(rx[mid_k]), float(ry[mid_k])
        K = setup['K']
        z_shadow = 0.25
        shadow_pt_c = np.array([(u_s - K[0, 2]) * z_shadow / K[0, 0], (v_s - K[1, 2]) * z_shadow / K[1, 1], z_shadow], dtype=np.float64)
        shadow_pt_w = T_wo[:3, :3] @ shadow_pt_c + T_wo[:3, 3]
        vox_w = shadow_pt_w.reshape(1, 1, 1, 3)
        cam_obs = np.zeros((1, 1, 1), dtype=bool)
        cam_free = np.zeros((1, 1, 1), dtype=bool)
        cam_band = np.zeros((1, 1, 1), dtype=bool)
        cam_cur_free = np.zeros((1, 1, 1), dtype=bool)
        cam_cur_band = np.zeros((1, 1, 1), dtype=bool)
        update_frustum_evidence_masks(
            camera_observed_mask=cam_obs,
            camera_free_mask=cam_free,
            camera_surface_band_mask=cam_band,
            camera_current_free_mask=cam_cur_free,
            camera_current_surface_band_mask=cam_cur_band,
            voxel_centers_w=vox_w,
            depth_m=res['filtered_env_depth_m'],
            valid_mask=res['env_valid_depth_after_robot_filter'],
            K=setup['K'],
            T_world_optical=T_wo,
            depth_min_m=0.05,
            depth_max_m=2.50,
            truncation_distance_m=0.030,
        )
        self.assertFalse(bool(cam_free[0, 0, 0]))
        self.assertFalse(bool(cam_cur_free[0, 0, 0]))
        self.assertFalse(bool(cam_obs[0, 0, 0]))

    def test_unknown_opening_bad_timing_future_opening_forbidden_and_binding_v2(self) -> None:
        setup = _sample_camera_setup()
        # 1) 禁止借用未来预抓开度
        with self.assertRaises(ValueError):
            GripperCaptureState(source='future_pregrasp', opening_m=0.057)

        syn = render_robot_and_world_boxes_synthetic_depth(
            base_pose_w=setup['base_pose_w'],
            q_arm_rad=setup['q_arm'],
            T_world_optical=setup['T_wo'],
            K=setup['K'],
            image_hw=setup['hw'],
            finger_gap_m=PARALLEL_FINGER_MAX_GAP_M,
        )
        # 2) 缺开度（source='unknown'）：禁止直接删点，只标歧义
        res_unk = filter_robot_body_depth(
            depth_m=syn['depth_m'],
            valid_depth=syn['valid_depth'],
            K=setup['K'],
            T_world_optical=setup['T_wo'],
            base_pose_w=setup['base_pose_w'],
            q_arm_rad=setup['q_arm'],
            gripper_state=GripperCaptureState(source='unknown', opening_m=None),
        )
        self.assertEqual(res_unk['summary']['n_confirmed_robot_pixels'], 0)
        self.assertEqual(res_unk['summary']['n_ambiguous_robot_pixels'], int(syn['gt_robot_mask'].sum()))

        # 3) 错误时序（关节角偏离 8°）：必须检出同步失败并禁止直接删点
        q_bad = setup['q_arm'].copy()
        q_bad[0] += np.deg2rad(8.0)
        res_bad = filter_robot_body_depth(
            depth_m=syn['depth_m'],
            valid_depth=syn['valid_depth'],
            K=setup['K'],
            T_world_optical=setup['T_wo'],
            base_pose_w=setup['base_pose_w'],
            q_arm_rad=q_bad,
            gripper_state=GripperCaptureState(source='measured', opening_m=PARALLEL_FINGER_MAX_GAP_M),
        )
        self.assertFalse(res_bad['summary']['pose_sync']['pose_sync_ok'])
        self.assertEqual(res_bad['summary']['n_confirmed_robot_pixels'], 0)
        self.assertGreater(res_bad['summary']['n_ambiguous_robot_pixels'], 0)

        # 4) 目标掩膜与本体完全重叠 -> 冲突拒绝且绑定 v2 校验与防篡改生效
        pred_meta = {
            'frame_id': 'syn_frame_0',
            'target_class': 'mug',
            'match_mode': 'broad',
            'backend': 'yoloe',
            'target_found': True,
            'match_status': 'detected_single',
            'n_dedup_matched': 1,
        }
        rf_conflict = filter_robot_body_depth(
            depth_m=syn['depth_m'],
            valid_depth=syn['valid_depth'],
            K=setup['K'],
            T_world_optical=setup['T_wo'],
            base_pose_w=setup['base_pose_w'],
            q_arm_rad=setup['q_arm'],
            gripper_state=GripperCaptureState(source='measured', opening_m=PARALLEL_FINGER_MAX_GAP_M),
            pred_target_mask=syn['gt_robot_mask'],
        )
        self.assertTrue(rf_conflict['summary']['target_conflict_reject'])
        val_v2 = validate_and_bind_frame_perception(
            expected_frame_id='syn_frame_0',
            expected_target_class='mug',
            expected_match_mode='broad',
            depth_m=syn['depth_m'],
            valid_depth=syn['valid_depth'],
            K=setup['K'],
            T_world_optical=setup['T_wo'],
            pred_target_mask=syn['gt_robot_mask'],
            pred_meta=pred_meta,
            robot_filter_result=rf_conflict,
        )
        self.assertEqual(val_v2['bound_record']['schema'], 'exp16_frame_perception_binding_v2')
        self.assertFalse(val_v2['eligible_for_candidate_generation'])
        self.assertFalse(val_v2['allow_target_exclusion_from_env'])
        # 合法绑定回验通过
        chk_ok = verify_bound_frame_decision(
            val_v2['bound_record'],
            expected_frame_id='syn_frame_0',
            expected_target_class='mug',
            expected_match_mode='broad',
            depth_m=syn['depth_m'],
            valid_depth=syn['valid_depth'],
            K=setup['K'],
            T_world_optical=setup['T_wo'],
            pred_target_mask=syn['gt_robot_mask'],
            pred_meta=pred_meta,
            robot_filter_result=rf_conflict,
        )
        self.assertTrue(chk_ok['verified'])
        # 篡改机器人过滤结果（企图用空过滤冒充）必须抛 ValueError
        with self.assertRaises(ValueError):
            verify_bound_frame_decision(
                val_v2['bound_record'],
                expected_frame_id='syn_frame_0',
                expected_target_class='mug',
                expected_match_mode='broad',
                depth_m=syn['depth_m'],
                valid_depth=syn['valid_depth'],
                K=setup['K'],
                T_world_optical=setup['T_wo'],
                pred_target_mask=syn['gt_robot_mask'],
                pred_meta=pred_meta,
                robot_filter_result=res_unk,
            )


class TestExp16BPregraspSafetyVerifier(unittest.TestCase):
    """16B 独立安全核验器：4 组最小可控几何基准、未知边界拦截与输入强校验。"""

    def _build_short_comfort_trajectory(self) -> tuple[np.ndarray, tuple[float, float, float], dict]:
        bp = (0.28, 0.0, 0.0)
        q0 = np.deg2rad(np.array([-10.0, -35.0, -65.0, 0.0, 85.0, 0.0], dtype=np.float64))
        q1 = np.deg2rad(np.array([+10.0, -35.0, -65.0, 0.0, 85.0, 0.0], dtype=np.float64))
        # 目标代理置于远离末端 30 cm 的安全前方（仅检验预抓阶段目标代理已启用且无碰）
        T_proxy = np.eye(4, dtype=np.float64)
        T_proxy[:3, 3] = np.array([1.05, 0.0, 0.55], dtype=np.float64)
        proxy = {'shape': 'cuboid', 'size_xyz': [0.06, 0.06, 0.08], 'world_pose_4x4': T_proxy.tolist()}
        return np.vstack([q0, q1]), bp, proxy

    def test_four_minimal_controlled_benchmarks_distinguished_with_default_strict_config(self) -> None:
        q_traj, bp, proxy = self._build_short_comfort_trajectory()
        model = get_cached_sphere_model()
        sph_mid, _ = model.compute_world_spheres(0.5 * (q_traj[0] + q_traj[1]), bp, 0.060)
        sph_end, _ = model.compute_world_spheres(q_traj[1], bp, 0.060)
        # 取右指球（位于末尾 16 颗中）在中点与终点的世界位置
        mid_finger_xyz = tuple(float(v) for v in sph_mid[-1, :3])
        end_finger_xyz = tuple(float(v) for v in sph_end[-1, :3])

        # 1) 已知自由通道 -> 必须在最严格默认配置下通过（LIMITED_OFFLINE_PASS）
        g_free = _make_full_workspace_free_grid()
        r_free = verify_pregrasp_trajectory(
            q_traj_rad=q_traj,
            base_pose_w=bp,
            pregrasp_opening_m=0.060,
            esdf_grid=g_free,
            static_fixture_shapes=[],
            predicted_target_proxy=proxy,
            q_start_expected_rad=q_traj[0],
        )
        self.assertEqual(r_free['overall_status'], STATUS_LIMITED_OFFLINE_PASS)
        self.assertTrue(r_free['allow_offline_pregrasp_pass'])
        self.assertFalse(r_free['eligible_for_physical_submission'])

        # 2) 终点处放置已知 20 mm 薄障碍 -> CONFIRMED_CONFLICT
        g_obs = _make_full_workspace_free_grid(obstacle_box=(end_finger_xyz, (0.020, 0.060, 0.060)))
        r_obs = verify_pregrasp_trajectory(
            q_traj_rad=q_traj,
            base_pose_w=bp,
            pregrasp_opening_m=0.060,
            esdf_grid=g_obs,
            static_fixture_shapes=[],
            predicted_target_proxy=proxy,
            q_start_expected_rad=q_traj[0],
        )
        self.assertEqual(r_obs['overall_status'], STATUS_CONFIRMED_CONFLICT)
        self.assertFalse(r_obs['allow_offline_pregrasp_pass'])
        self.assertEqual(r_obs['first_conflict']['category'], 'esdf_known_obstacle_collision')

        # 3) 相同位置改为未知且故意填 +10.0 m 哨兵 -> INSUFFICIENT_EVIDENCE（绝不报确认碰撞也绝不放行！）
        g_unk = _make_full_workspace_free_grid(
            unknown_box=(end_finger_xyz, (0.060, 0.060, 0.060)),
            unknown_fill_value_m=10.0,
        )
        r_unk = verify_pregrasp_trajectory(
            q_traj_rad=q_traj,
            base_pose_w=bp,
            pregrasp_opening_m=0.060,
            esdf_grid=g_unk,
            static_fixture_shapes=[],
            predicted_target_proxy=proxy,
            q_start_expected_rad=q_traj[0],
        )
        self.assertEqual(r_unk['overall_status'], STATUS_INSUFFICIENT_EVIDENCE)
        self.assertEqual(r_unk['issue_categories'], [STATUS_INSUFFICIENT_EVIDENCE])
        self.assertFalse(r_unk['allow_offline_pregrasp_pass'])

        # 4) 两航点之间中点处放置 20 mm 薄障碍（起终两点均自由，验证连续细分拦截！）
        g_mid = _make_full_workspace_free_grid(obstacle_box=(mid_finger_xyz, (0.040, 0.020, 0.080)))
        r_mid = verify_pregrasp_trajectory(
            q_traj_rad=q_traj,
            base_pose_w=bp,
            pregrasp_opening_m=0.060,
            esdf_grid=g_mid,
            static_fixture_shapes=[],
            predicted_target_proxy=proxy,
            q_start_expected_rad=q_traj[0],
        )
        self.assertEqual(r_mid['overall_status'], STATUS_CONFIRMED_CONFLICT)
        self.assertEqual(r_mid['first_conflict']['category'], 'esdf_known_obstacle_collision')
        # 对照：若关闭连续细分与扫掠膨胀，纯查 2 个离散航点则会漏检该中点薄障碍
        r_mid_discrete = verify_pregrasp_trajectory(
            q_traj_rad=q_traj,
            base_pose_w=bp,
            pregrasp_opening_m=0.060,
            esdf_grid=g_mid,
            static_fixture_shapes=[],
            predicted_target_proxy=proxy,
            q_start_expected_rad=q_traj[0],
            config=PregraspSafetyVerifierConfig(
                enable_continuous_subdivision=False,
                apply_swept_half_step_pad=False,
            ),
        )
        self.assertEqual(r_mid_discrete['overall_status'], STATUS_LIMITED_OFFLINE_PASS)

    def test_input_invalid_cases_and_unknown_sentinel_probe_intercepted(self) -> None:
        q_traj, bp, proxy = self._build_short_comfort_trajectory()
        g_free = _make_full_workspace_free_grid()

        # 1) 旧站位 base_footprint 地图必须判 INPUT_INVALID
        g_stale = g_free.transform_to_base_frame((0.50, 0.0, 0.0))
        r_stale = verify_pregrasp_trajectory(
            q_traj_rad=q_traj,
            base_pose_w=bp,
            pregrasp_opening_m=0.060,
            esdf_grid=g_stale,
            static_fixture_shapes=[],
            predicted_target_proxy=proxy,
            q_start_expected_rad=q_traj[0],
        )
        self.assertEqual(r_stale['overall_status'], STATUS_INPUT_INVALID)

        # 2) 缺失目标代理（预抓阶段默认强制启用）必须判 INPUT_INVALID
        r_no_proxy = verify_pregrasp_trajectory(
            q_traj_rad=q_traj,
            base_pose_w=bp,
            pregrasp_opening_m=0.060,
            esdf_grid=g_free,
            static_fixture_shapes=[],
            predicted_target_proxy=None,
            q_start_expected_rad=q_traj[0],
        )
        self.assertEqual(r_no_proxy['overall_status'], STATUS_INPUT_INVALID)

        # 3) 起点超舒适限位（模拟旧左斜视 J4 = -65.72°）必须判 CONFIRMED_CONFLICT
        q_bad_start = q_traj.copy()
        q_bad_start[0, 3] = np.deg2rad(-65.72)
        r_lim = verify_pregrasp_trajectory(
            q_traj_rad=q_bad_start,
            base_pose_w=bp,
            pregrasp_opening_m=0.060,
            esdf_grid=g_free,
            static_fixture_shapes=[],
            predicted_target_proxy=proxy,
            q_start_expected_rad=q_bad_start[0],
        )
        self.assertEqual(r_lim['overall_status'], STATUS_CONFIRMED_CONFLICT)
        self.assertEqual(r_lim['first_conflict']['category'], 'joint_comfort_limit_violation')

        # 4) 单球混合未知边界探针（模拟 B2 +10 m 哨兵紧邻 -14.14 mm 已知障碍）必拦截
        esdf = np.full((5, 5, 5), 10.0, dtype=np.float32)
        obs = np.zeros((5, 5, 5), dtype=bool)
        esdf[2, 2, 2] = -0.01414
        obs[2, 2, 2] = True
        g_mix = UniformESDFGrid(
            name='mix_probe',
            esdf_m=esdf,
            observed_mask=obs,
            voxel_size_m=0.010,
            center_pose_wxyz=(1.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0),
            frame_id='world',
            unknown_fill_value_m=10.0,
            backend_known_mask=obs.copy(),
            camera_observed_mask=obs.copy(),
        )
        rows = verify_world_sphere_probes(
            g_mix,
            [
                {'name': 'mixed_2.5mm_r20', 'world_xyz': [1.0025, 0.0, 0.5], 'radius_m': 0.020},
                {'name': 'mixed_2.5mm_r1', 'world_xyz': [1.0025, 0.0, 0.5], 'radius_m': 0.001},
            ],
        )
        self.assertFalse(rows[0]['allow_pass'])
        self.assertEqual(rows[0]['independent_status'], STATUS_CONFIRMED_CONFLICT)
        self.assertIn(STATUS_INSUFFICIENT_EVIDENCE, rows[0]['issue_categories'])
        self.assertFalse(rows[1]['allow_pass'])
        self.assertEqual(rows[1]['independent_status'], STATUS_INSUFFICIENT_EVIDENCE)


if __name__ == '__main__':
    unittest.main()
