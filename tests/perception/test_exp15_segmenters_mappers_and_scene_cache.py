"""exp15_rgbd_mapping 离线单元测试（基础 Python 可直接运行，零 GPU / Isaac Sim 依赖）。

覆盖：
1. 15A 分割协议状态机（detected_single / not_detected / unsupported_category /
   multi_instance_ambiguous / no_valid_depth）、同义提示去重与非目标障碍保留；
2. 模块注册严格报错（缺失 ultralytics / nvblox_torch 时抛 ModuleDependencyError，无静默回退）；
3. 15B UniformESDFGrid 统一契约（体素中心公式、轴序、符号、三线性插值、SE(2) 底盘刚体变换、
   无损序列化与内容哈希防篡改校验）；
4. 解析盒体精确 SDF 与针孔深度射线相交；
5. cuRobo 场景缓存旋转漏洞复现与修复核验（旧签名漏旋转 vs 修复签名检出旋转且对 q/-q 双覆盖不变）。
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.modules.spec import ModuleDependencyError
from mobile_manipulator.perception.mapping import create_volumetric_mapper
from mobile_manipulator.perception.mappers.esdf_grid import (
    UniformESDFGrid,
    exact_aabb_sdf,
    load_esdf_grid_npz,
    render_analytical_boxes_depth,
    save_esdf_grid_npz,
    update_frustum_evidence_masks,
)
from mobile_manipulator.perception.segmentation import create_segmenter
from mobile_manipulator.perception.segmenters.base import (
    InstanceDetection,
    evaluate_perception_candidate_gate,
    resolve_target_and_obstacle_masks,
    validate_and_bind_frame_perception,
    verify_bound_frame_decision,
    verify_multiview_target_identity,
)
from mobile_manipulator.planning.curobo.esdf_scene_adapter import (
    CuRoboHybridSceneAdapter,
    _resolve_esdf_grid_for_base_pose,
)
from mobile_manipulator.planning.curobo.grasp_planner import (
    CuRoboGraspPlanner,
    _canonicalize_quat_wxyz,
    compute_cuboid_scene_signature,
)
from types import SimpleNamespace
from unittest.mock import patch


def _rect_mask(hw: tuple[int, int], y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    m = np.zeros(hw, dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


class TestExp15SegmenterProtocol(unittest.TestCase):
    def test_all_five_statuses_and_obstacle_preservation(self) -> None:
        hw = (100, 120)
        m_left = _rect_mask(hw, 20, 50, 10, 40)       # 900 px
        m_left_syn = _rect_mask(hw, 21, 50, 11, 40)   # high-IoU synonym duplicate of m_left
        m_right = _rect_mask(hw, 20, 50, 70, 100)     # 900 px spatially separated
        m_other = _rect_mask(hw, 60, 85, 45, 70)      # 625 px non-target obstacle

        det_box1 = InstanceDetection(0, 0, 'box', 0.85, (10, 20, 40, 50), m_left, int(m_left.sum()))
        det_box_syn = InstanceDetection(1, 1, 'cardboard box', 0.72, (11, 21, 40, 50), m_left_syn, int(m_left_syn.sum()))
        det_box2 = InstanceDetection(2, 0, 'box', 0.80, (70, 20, 100, 50), m_right, int(m_right.sum()))
        det_can = InstanceDetection(3, 3, 'can', 0.90, (45, 60, 70, 85), m_other, int(m_other.sum()))

        # 1) 同义提示高重叠去重 -> detected_single，且保留非目标障碍 det_can
        r_single = resolve_target_and_obstacle_masks(
            image_hw=hw,
            target_class='box',
            detections=[det_box1, det_box_syn, det_can],
            strict_allowed_names=('box', 'cardboard box'),
            broad_allowed_names=('box', 'cardboard box'),
            match_mode='strict',
        )
        self.assertEqual(r_single['match_status'], 'detected_single')
        self.assertTrue(r_single['target_found'])
        self.assertEqual(r_single['n_dedup_matched'], 1)
        self.assertEqual(int(r_single['obstacle_mask'].sum()), int(m_other.sum()))

        # 2) 空间分离同类双实例 -> multi_instance_ambiguous，严禁猜测拍板，且把歧义实例也保守并入障碍
        r_amb = resolve_target_and_obstacle_masks(
            image_hw=hw,
            target_class='box',
            detections=[det_box1, det_box2, det_can],
            strict_allowed_names=('box', 'cardboard box'),
            broad_allowed_names=('box', 'cardboard box'),
            match_mode='strict',
        )
        self.assertEqual(r_amb['match_status'], 'multi_instance_ambiguous')
        self.assertFalse(r_amb['target_found'])
        self.assertEqual(int(r_amb['target_mask'].sum()), 0)
        self.assertGreaterEqual(int(r_amb['obstacle_mask'].sum()), int(m_left.sum() + m_right.sum() + m_other.sum()))

        # 3) 类别不支持 -> unsupported_category，但非目标障碍掩膜完整保留
        r_unsup = resolve_target_and_obstacle_masks(
            image_hw=hw,
            target_class='can',
            detections=[det_box1, det_can],
            strict_allowed_names=(),
            broad_allowed_names=(),
            match_mode='strict',
        )
        self.assertEqual(r_unsup['match_status'], 'unsupported_category')
        self.assertFalse(r_unsup['target_found'])
        self.assertGreater(int(r_unsup['obstacle_mask'].sum()), 0)

        # 4) 支持类别但无匹配 -> not_detected，且保留障碍
        r_miss = resolve_target_and_obstacle_masks(
            image_hw=hw,
            target_class='bottle',
            detections=[det_can],
            strict_allowed_names=('bottle',),
            broad_allowed_names=('bottle',),
            match_mode='strict',
        )
        self.assertEqual(r_miss['match_status'], 'not_detected')
        self.assertFalse(r_miss['target_found'])
        self.assertEqual(int(r_miss['obstacle_mask'].sum()), int(m_other.sum()))

        # 5) 命中但无有效深度 -> no_valid_depth
        depth_zero = np.zeros(hw, dtype=np.float32)
        r_nodep = resolve_target_and_obstacle_masks(
            image_hw=hw,
            target_class='box',
            detections=[det_box1],
            strict_allowed_names=('box',),
            broad_allowed_names=('box',),
            match_mode='strict',
            depth_m=depth_zero,
        )
        self.assertEqual(r_nodep['match_status'], 'no_valid_depth')
        self.assertFalse(r_nodep['target_found'])

    def test_strict_dependency_errors_without_silent_fallback(self) -> None:
        if importlib.util.find_spec('ultralytics') is None:
            with self.assertRaises(ModuleDependencyError):
                create_segmenter('yoloe_text_seg')
            with self.assertRaises(ModuleDependencyError):
                create_segmenter('yolo26_coco_seg')
        if importlib.util.find_spec('nvblox_torch') is None:
            with self.assertRaises(ModuleDependencyError):
                create_volumetric_mapper('nvblox_torch_mapper')


class TestExp15UniformESDFGridAndAnalytical(unittest.TestCase):
    def test_esdf_contract_se2_invariance_and_roundtrip(self) -> None:
        shape = (20, 16, 12)
        vs = 0.02
        center = (1.0, 0.1, 0.6)
        grid0 = UniformESDFGrid(
            name='unit_box',
            esdf_m=np.zeros(shape, dtype=np.float32),
            observed_mask=np.ones(shape, dtype=bool),
            voxel_size_m=vs,
            center_pose_wxyz=(center[0], center[1], center[2], 1.0, 0.0, 0.0, 0.0),
            frame_id='world',
            backend_name='analytical_unit',
            backend_version='v1',
            data_source='unit_test',
            view_names_order=('v0', 'v1'),
        )
        pts_w = grid0.voxel_centers_in_frame()
        sdf = exact_aabb_sdf(pts_w.reshape(-1, 3), center, (0.12, 0.08, 0.10)).reshape(shape).astype(np.float32)
        obs = pts_w[..., 0] <= 1.04
        grid = UniformESDFGrid(
            name='unit_box',
            esdf_m=sdf,
            observed_mask=obs,
            voxel_size_m=vs,
            center_pose_wxyz=(center[0], center[1], center[2], 1.0, 0.0, 0.0, 0.0),
            frame_id='world',
            backend_name='analytical_unit',
            backend_version='v1',
            data_source='unit_test',
            view_names_order=('v0', 'v1'),
        )

        # 内部 < 0，外部 > 0
        q_pts_w = np.array([
            [1.0, 0.1, 0.6],    # center -> inside (<0)
            [0.85, 0.1, 0.6],   # outside front (>0)
            [1.0, 0.19, 0.6],   # outside side (>0)
        ])
        d_w, o_w = grid.query_points_trilinear(q_pts_w)
        self.assertLess(float(d_w[0]), -0.02)
        self.assertGreater(float(d_w[1]), 0.05)
        self.assertTrue(bool(o_w[1]))

        # 底盘平移+偏航刚体变换后，在同一物理点（变换至 base_footprint 系）查询结果必须完全一致
        bp = (0.33, -0.12, 0.25)
        grid_b = grid.transform_to_base_frame(bp)
        self.assertEqual(grid_b.frame_id, 'base_footprint')
        c, s = math.cos(-bp[2]), math.sin(-bp[2])
        R_bw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        q_pts_b = (q_pts_w - np.array([[bp[0], bp[1], 0.0]])) @ R_bw.T
        d_b, o_b = grid_b.query_points_trilinear(q_pts_b)
        np.testing.assert_allclose(d_b, d_w, atol=1e-5)
        np.testing.assert_array_equal(o_b, o_w)

        # 无损保存/加载 + 哈希一致
        with tempfile.TemporaryDirectory() as td:
            p = save_esdf_grid_npz(grid, Path(td) / 'g.npz')
            loaded = load_esdf_grid_npz(p)
            self.assertEqual(loaded.map_version_hash(), grid.map_version_hash())
            np.testing.assert_array_equal(loaded.esdf_m, grid.esdf_m)
            np.testing.assert_array_equal(loaded.observed_mask, grid.observed_mask)

    def test_curobo_float32_voxel_dims_truncation_guard(self) -> None:
        # 复现 cuRobo Mapper 返回 float32 voxel_size (0.009999999776482582) 时
        # float32(60 * vs) / float32(vs) = 59.999996 -> wp.int32 截断为 59 的真实上游陷阱，
        # 并验证逐轴 nextafter 防护确保 int(float32(d)/float32(vs)) == n 且 round(d/vs) == n。
        vs = float(np.float32(0.01))
        vs_f32 = np.float32(vs)
        raw_d = np.float32(60.0 * vs)
        self.assertEqual(int(raw_d / vs_f32), 59)  # 复现原始截断陷阱
        for n in (40, 60, 70, 80, 100, 120):
            d_f32 = np.float32(float(n) * vs)
            while int(d_f32 / vs_f32) < n:
                d_f32 = np.nextafter(d_f32, np.float32(np.inf))
            self.assertEqual(int(d_f32 / vs_f32), n)
            self.assertEqual(round(float(d_f32) / vs), n)

    def test_analytical_ray_depth_hits_front_face_accurately(self) -> None:
        K = np.array([[500.0, 0.0, 160.0], [0.0, 500.0, 120.0], [0.0, 0.0, 1.0]])
        # 相机在 (0,0,0)，光学轴 +Z 朝世界 +X：X_opt=-Y_w, Y_opt=-Z_w, Z_opt=+X_w
        T_wo = np.eye(4)
        T_wo[:3, 0] = [0.0, -1.0, 0.0]
        T_wo[:3, 1] = [0.0, 0.0, -1.0]
        T_wo[:3, 2] = [1.0, 0.0, 0.0]
        depth, valid = render_analytical_boxes_depth(
            boxes=[([1.0, 0.0, 0.0], [0.20, 0.20, 0.20])],
            K=K,
            T_world_optical=T_wo,
            image_hw=(240, 320),
        )
        # 盒体前表面在 x = 1.0 - 0.10 = 0.90 m，中心像素 (120, 160) 应精确命中 0.90 m
        self.assertTrue(bool(valid[120, 160]))
        self.assertAlmostEqual(float(depth[120, 160]), 0.90, places=5)


class TestExp15SceneCacheRotationFix(unittest.TestCase):
    def test_legacy_signature_misses_rotation_and_fixed_detects_it(self) -> None:
        base_pose = (0.28, 0.0, 0.0)
        dims = (0.30, 0.04, 0.16)
        pose_yaw0 = (0.70, 0.0, 0.60, 1.0, 0.0, 0.0, 0.0)
        pose_yaw90 = (0.70, 0.0, 0.60, math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0))
        pose_yaw90_neg = tuple(list(pose_yaw90[:3]) + [-v for v in pose_yaw90[3:]])

        # 复现旧缺陷：include_rotation=False 时原地旋转 90° 签名完全相同（漏刷新）
        old0 = compute_cuboid_scene_signature(base_pose, [('s_000', dims, pose_yaw0)], include_rotation=False)
        old90 = compute_cuboid_scene_signature(base_pose, [('s_000', dims, pose_yaw90)], include_rotation=False)
        self.assertEqual(old0, old90)

        # 修复后：include_rotation=True 时原地旋转 90° 签名必然变化
        new0 = compute_cuboid_scene_signature(base_pose, [('s_000', dims, pose_yaw0)], include_rotation=True)
        new90 = compute_cuboid_scene_signature(base_pose, [('s_000', dims, pose_yaw90)], include_rotation=True)
        new90_neg = compute_cuboid_scene_signature(base_pose, [('s_000', dims, pose_yaw90_neg)], include_rotation=True)
        self.assertNotEqual(new0, new90)
        # 四元数双覆盖 q 与 -q 表示同一旋转，规范化后签名保持一致避免无谓刷新
        self.assertEqual(new90, new90_neg)
        self.assertEqual(_canonicalize_quat_wxyz(pose_yaw90[3:]), _canonicalize_quat_wxyz(pose_yaw90_neg[3:]))

    def test_grasp_planner_wrapper_rotation_cache_regression(self) -> None:
        """回归测试原 grasp_planner.py 的原地旋转缓存刷新（初载=1, 转90°=2, 重复=2, 强刷=3）。"""
        writes: list = []
        planner = SimpleNamespace(
            clear_scene_cache=lambda: None,
            update_world=writes.append,
            scene_collision_checker=SimpleNamespace(collision_types={}, get_obstacle_names=lambda **kw: []),
        )
        wrapper = SimpleNamespace(
            _Cuboid=SimpleNamespace,
            _Scene=SimpleNamespace,
            planner=planner,
            _scene_signature=None,
            _loaded_target_obstacle_name=None,
        )
        obj = SimpleNamespace(shape='cuboid', size=(0.12, 0.04, 0.06))
        validator = SimpleNamespace(scene_shapes=[])
        expected_counts = [1, 2, 2, 3]
        for (rot_90, force), exp_cnt in zip([(0, False), (1, False), (1, False), (1, True)], expected_counts):
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = [1.0, 0.0, 0.55]
            if rot_90:
                T[:2, :2] = [[0.0, -1.0], [1.0, 0.0]]
            CuRoboGraspPlanner.load_scene_from_validator(
                wrapper,
                validator,
                (0.0, 0.0, 0.0),
                online_target_spec=obj,
                online_target_world_pose=T,
                force=force,
            )
            self.assertEqual(len(writes), exp_cnt)


class TestExp15DFixesAndCounterexamples(unittest.TestCase):
    def test_depth_check_intersects_valid_depth_with_finite_range_and_preserves_obstacle(self) -> None:
        """15D.1 反例：valid_depth 全真但深度为 NaN/0/负值/超量程时必须判 no_valid_depth 且保留障碍。"""
        hw = (20, 20)
        mask = np.ones(hw, dtype=bool)
        inst = InstanceDetection(0, 0, 'box', 0.93, (0, 0, 20, 20), mask, int(mask.sum()))
        for bad_d in (np.nan, np.inf, 0.0, -0.5, 0.02, 5.0):
            res = resolve_target_and_obstacle_masks(
                image_hw=hw,
                target_class='box',
                detections=[inst],
                strict_allowed_names=('box',),
                broad_allowed_names=('box',),
                depth_m=np.full(hw, bad_d, dtype=np.float32),
                valid_depth=np.ones(hw, dtype=bool),
            )
            self.assertEqual(res['match_status'], 'no_valid_depth', msg=f'failed for bad_d={bad_d}')
            self.assertFalse(res['target_found'])
            self.assertEqual(int(res['target_mask'].sum()), 0)
            self.assertEqual(int(res['obstacle_mask'].sum()), int(mask.sum()))

        # 合法深度 + valid_depth=False -> 同样拒为 no_valid_depth
        res_vfalse = resolve_target_and_obstacle_masks(
            image_hw=hw,
            target_class='box',
            detections=[inst],
            strict_allowed_names=('box',),
            broad_allowed_names=('box',),
            depth_m=np.full(hw, 1.0, dtype=np.float32),
            valid_depth=np.zeros(hw, dtype=bool),
        )
        self.assertEqual(res_vfalse['match_status'], 'no_valid_depth')
        self.assertFalse(res_vfalse['target_found'])

        # 合法深度 + valid_depth=True -> detected_single
        res_ok = resolve_target_and_obstacle_masks(
            image_hw=hw,
            target_class='box',
            detections=[inst],
            strict_allowed_names=('box',),
            broad_allowed_names=('box',),
            depth_m=np.full(hw, 1.0, dtype=np.float32),
            valid_depth=np.ones(hw, dtype=bool),
        )
        self.assertEqual(res_ok['match_status'], 'detected_single')
        self.assertTrue(res_ok['target_found'])
        self.assertEqual(res_ok['valid_depth_pixels_in_target'], 400)

        # 深度形状不匹配立即报错
        with self.assertRaises(ValueError):
            resolve_target_and_obstacle_masks(
                image_hw=hw,
                target_class='box',
                detections=[inst],
                strict_allowed_names=('box',),
                broad_allowed_names=('box',),
                depth_m=np.ones((10, 10), dtype=np.float32),
            )

    def test_perception_candidate_gate_blocks_contradictions_and_29_30_boundary(self) -> None:
        """15D.1 反例：冲突状态、元数据不符、坏深度、29/30 点边界，且通过也不直接放行物理提交。"""
        hw = (10, 10)
        mask_ok = np.ones(hw, dtype=bool)
        depth_ok = np.full(hw, 0.85, dtype=np.float32)
        vd_ok = np.ones(hw, dtype=bool)

        # 1) 四种失败状态即使传入 target_found=True 与 30 点也必须全部拦截且禁止移除障碍
        for bad_status in ('not_detected', 'unsupported_category', 'multi_instance_ambiguous', 'no_valid_depth', 'bogus'):
            g = evaluate_perception_candidate_gate(
                target_found=True,
                match_status=bad_status,
                target_3d_points=30,
            )
            self.assertFalse(g['eligible_for_candidate_generation'], msg=bad_status)
            self.assertFalse(g['allow_target_exclusion_from_env'], msg=bad_status)
            self.assertFalse(g['eligible_for_physical_submission'], msg=bad_status)

        # 2) target_found=False 但 status=detected_single -> 矛盾拦截
        g_contra = evaluate_perception_candidate_gate(
            target_found=False, match_status='detected_single', target_3d_points=50,
        )
        self.assertFalse(g_contra['eligible_for_candidate_generation'])
        self.assertFalse(g_contra['allow_target_exclusion_from_env'])

        # 3) 29 点拦截 / 30 点通过（仅放行候选生成，绝不放行物理提交）
        g_29 = evaluate_perception_candidate_gate(
            target_found=True,
            match_status='detected_single',
            target_3d_points=29,
            min_target_3d_points=30,
            n_dedup_matched=1,
            pred_target_mask=mask_ok,
            depth_m=depth_ok,
            valid_depth=vd_ok,
            expected_image_hw=hw,
            pred_frame_id='f0',
            expected_frame_id='f0',
            pred_target_class='bottle',
            expected_target_class='bottle',
            pred_match_mode='broad',
            expected_match_mode='broad',
            backend='a1_yoloe',
        )
        self.assertFalse(g_29['eligible_for_candidate_generation'])
        self.assertFalse(g_29['allow_target_exclusion_from_env'])

        g_30 = evaluate_perception_candidate_gate(
            target_found=True,
            match_status='detected_single',
            target_3d_points=30,
            min_target_3d_points=30,
            n_dedup_matched=1,
            pred_target_mask=mask_ok,
            depth_m=depth_ok,
            valid_depth=vd_ok,
            expected_image_hw=hw,
            pred_frame_id='f0',
            expected_frame_id='f0',
            pred_target_class='bottle',
            expected_target_class='bottle',
            pred_match_mode='broad',
            expected_match_mode='broad',
            backend='a1_yoloe',
        )
        self.assertTrue(g_30['eligible_for_candidate_generation'])
        self.assertTrue(g_30['allow_target_exclusion_from_env'])
        self.assertFalse(g_30['eligible_for_physical_submission'])

        # 4) 帧、类别、模式、形状、多实例、oracle、坏深度任一不符均拦截
        bad_overrides = [
            {'pred_frame_id': 'wrong_frame'},
            {'pred_target_class': 'mug'},
            {'pred_match_mode': 'strict'},
            {'expected_image_hw': (20, 20)},
            {'n_dedup_matched': 2},
            {'backend': 'oracle_instance_seg'},
            {'depth_m': np.zeros(hw, dtype=np.float32)},
            {'depth_m': np.full(hw, np.nan, dtype=np.float32)},
        ]
        base_kw = dict(
            target_found=True,
            match_status='detected_single',
            target_3d_points=50,
            min_target_3d_points=30,
            n_dedup_matched=1,
            pred_target_mask=mask_ok,
            depth_m=depth_ok,
            valid_depth=vd_ok,
            expected_image_hw=hw,
            pred_frame_id='f0',
            expected_frame_id='f0',
            pred_target_class='bottle',
            expected_target_class='bottle',
            pred_match_mode='broad',
            expected_match_mode='broad',
            backend='a1_yoloe',
        )
        for ov in bad_overrides:
            kw = dict(base_kw)
            kw.update(ov)
            res = evaluate_perception_candidate_gate(**kw)
            self.assertFalse(res['eligible_for_candidate_generation'], msg=f'failed to reject {ov}')
            self.assertFalse(res['allow_target_exclusion_from_env'], msg=f'failed to block env exclusion for {ov}')

    def test_hybrid_adapter_frame_base_checks_and_unknown_fill_cache(self) -> None:
        """15D.2 反例：拒绝旧站位/无溯源/未知坐标系，正确变换含偏航世界系，且填充值改变必刷新缓存。"""
        writes: list = []
        planner = SimpleNamespace(
            clear_scene_cache=lambda: None,
            update_world=writes.append,
            scene_collision_checker=SimpleNamespace(collision_types={}, get_obstacle_names=lambda **kw: []),
        )
        adapter = SimpleNamespace(
            _Cuboid=SimpleNamespace,
            _SceneCfg=SimpleNamespace,
            planner=planner,
            _scene_signature=None,
            cache_hit_count=0,
            reload_count=0,
            voxel_buffer_capacity=200,
            _torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None)),
            last_update_ms=0.0,
            last_transfer_ms=0.0,
            last_loaded_meta={},
            _loaded_cuboids_base=[],
            _loaded_esdf_base=None,
            _loaded_base_pose_w=None,
        )

        def fake_convert(self, **kw):
            val = kw['unknown_occupied_value_m'] if kw.get('unknown_as_occupied') else kw.get('unknown_free_value_m', 10.0)
            return np.where(self.observed_mask, self.esdf_m, val)

        u_world = UniformESDFGrid(
            name='probe',
            esdf_m=np.ones((3, 3, 3), dtype=np.float32),
            observed_mask=np.zeros((3, 3, 3), dtype=bool),
            voxel_size_m=0.01,
            center_pose_wxyz=(1.0, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0),
            frame_id='world',
        )

        with patch.object(UniformESDFGrid, 'to_curobo_voxel_grid', fake_convert):
            # 1) 未知坐标系 other_camera -> 立即拒绝
            u_other = UniformESDFGrid(
                name='bad_cam',
                esdf_m=np.ones((3, 3, 3), dtype=np.float32),
                observed_mask=np.zeros((3, 3, 3), dtype=bool),
                voxel_size_m=0.01,
                center_pose_wxyz=(1.0, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0),
                frame_id='other_camera',
            )
            with self.assertRaises(ValueError):
                CuRoboHybridSceneAdapter.load_hybrid_scene(adapter, base_pose_w=(0.3, 0.0, 0.0), esdf_grid_world=u_other)

            # 2) 无溯源 base_footprint -> 立即拒绝
            u_no_prov = UniformESDFGrid(
                name='no_prov',
                esdf_m=np.ones((3, 3, 3), dtype=np.float32),
                observed_mask=np.zeros((3, 3, 3), dtype=bool),
                voxel_size_m=0.01,
                center_pose_wxyz=(0.7, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0),
                frame_id='base_footprint',
            )
            with self.assertRaises(ValueError):
                CuRoboHybridSceneAdapter.load_hybrid_scene(adapter, base_pose_w=(0.3, 0.0, 0.0), esdf_grid_world=u_no_prov)

            # 3) 0.3m 站位变换后的 base_footprint 网格误用于 0.5m 新站位 -> 立即拒绝！
            reused_03 = u_world.transform_to_base_frame((0.3, 0.0, 0.0))
            with self.assertRaises(ValueError):
                CuRoboHybridSceneAdapter.load_hybrid_scene(adapter, base_pose_w=(0.5, 0.0, 0.0), esdf_grid_world=reused_03)

            # 4) 偏航不符的 base_footprint 网格 -> 立即拒绝！
            reused_yaw = u_world.transform_to_base_frame((0.3, 0.0, 0.25))
            with self.assertRaises(ValueError):
                CuRoboHybridSceneAdapter.load_hybrid_scene(adapter, base_pose_w=(0.3, 0.0, -0.25), esdf_grid_world=reused_yaw)

            # 5) 世界系网格随 0.3 -> 0.5 m 以及含偏航站位精确转换
            r03 = CuRoboHybridSceneAdapter.load_hybrid_scene(adapter, base_pose_w=(0.3, 0.0, 0.0), esdf_grid_world=u_world)
            self.assertAlmostEqual(r03['esdf']['center_pose_base_wxyz'][0], 0.7, places=5)
            r05 = CuRoboHybridSceneAdapter.load_hybrid_scene(adapter, base_pose_w=(0.5, 0.0, 0.0), esdf_grid_world=u_world)
            self.assertAlmostEqual(r05['esdf']['center_pose_base_wxyz'][0], 0.5, places=5)
            # 含偏航站位 (0.3, 0.1, +pi/2): 世界点 (1.0, 0.0, 0.6) 相对底盘 delta=(+0.7, -0.1) 旋 -pi/2 -> (-0.1, -0.7, 0.6)
            ryaw = CuRoboHybridSceneAdapter.load_hybrid_scene(
                adapter, base_pose_w=(0.3, 0.1, math.pi / 2.0), esdf_grid_world=u_world,
            )
            self.assertAlmostEqual(ryaw['esdf']['center_pose_base_wxyz'][0], -0.1, places=5)
            self.assertAlmostEqual(ryaw['esdf']['center_pose_base_wxyz'][1], -0.7, places=5)
            self.assertAlmostEqual(ryaw['esdf']['center_pose_base_wxyz'][2], 0.6, places=5)

            # 6) 未知区填充值 -5 mm -> 重复命中缓存 -> 改 -30 mm 自动刷新 -> 重复命中 -> force=True 强制刷新
            w_before = len(writes)
            s1 = CuRoboHybridSceneAdapter.load_hybrid_scene(
                adapter, base_pose_w=(0.3, 0.0, 0.0), esdf_grid_world=u_world,
                unknown_as_occupied=True, unknown_occupied_value_m=-0.005, force=False,
            )
            self.assertTrue(s1['reloaded'])
            self.assertAlmostEqual(float(writes[-1].voxel[0][0, 0, 0]), -0.005, places=6)

            s1_rep = CuRoboHybridSceneAdapter.load_hybrid_scene(
                adapter, base_pose_w=(0.3, 0.0, 0.0), esdf_grid_world=u_world,
                unknown_as_occupied=True, unknown_occupied_value_m=-0.005, force=False,
            )
            self.assertFalse(s1_rep['reloaded'])
            self.assertTrue(s1_rep['cache_hit'])

            s2 = CuRoboHybridSceneAdapter.load_hybrid_scene(
                adapter, base_pose_w=(0.3, 0.0, 0.0), esdf_grid_world=u_world,
                unknown_as_occupied=True, unknown_occupied_value_m=-0.030, force=False,
            )
            self.assertTrue(s2['reloaded'])
            self.assertAlmostEqual(float(writes[-1].voxel[0][0, 0, 0]), -0.030, places=6)

            s2_rep = CuRoboHybridSceneAdapter.load_hybrid_scene(
                adapter, base_pose_w=(0.3, 0.0, 0.0), esdf_grid_world=u_world,
                unknown_as_occupied=True, unknown_occupied_value_m=-0.030, force=False,
            )
            self.assertFalse(s2_rep['reloaded'])

            s2_force = CuRoboHybridSceneAdapter.load_hybrid_scene(
                adapter, base_pose_w=(0.3, 0.0, 0.0), esdf_grid_world=u_world,
                unknown_as_occupied=True, unknown_occupied_value_m=-0.030, force=True,
            )
            self.assertTrue(s2_force['reloaded'])
            self.assertEqual(len(writes), w_before + 3)

    def test_esdf_auxiliary_evidence_masks_and_roundtrip_and_output_guard(self) -> None:
        """15D.3：验证分离证据掩膜（后端已知/相机空闲/截断带/图外）序列化与只读目录写保护。"""
        shape = (8, 8, 8)
        bk = np.zeros(shape, dtype=bool)
        bk[2:6, 2:6, 2:6] = True
        cf = np.zeros(shape, dtype=bool)
        cf[0:4, 2:6, 2:6] = True
        cb = np.zeros(shape, dtype=bool)
        cb[4:6, 2:6, 2:6] = True
        co = cf | cb
        common = bk & co
        grid = UniformESDFGrid(
            name='aux_test',
            esdf_m=np.full(shape, 0.05, dtype=np.float32),
            observed_mask=common,
            voxel_size_m=0.02,
            center_pose_wxyz=(1.0, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0),
            backend_known_mask=bk,
            camera_observed_mask=co,
            camera_free_mask=cf,
            camera_surface_band_mask=cb,
        )
        st = grid.summary_stats()
        self.assertEqual(st['backend_known_voxels'], int(bk.sum()))
        self.assertEqual(st['camera_free_voxels'], int(cf.sum()))
        self.assertEqual(st['camera_surface_band_voxels'], int(cb.sum()))
        self.assertEqual(st['observed_voxels'], int(common.sum()))

        # 查询图内已知、图内未知、图外三类点
        pts = np.array([
            [1.0, 0.0, 0.6],     # in bounds, observed
            [0.95, -0.05, 0.55], # in bounds (voxel 1,1,1), unknown
            [5.0, 5.0, 5.0],     # out of bounds
        ])
        det = grid.query_points_detailed(pts)
        self.assertTrue(bool(det['in_bounds'][0] and det['observed'][0]))
        self.assertTrue(bool(det['unknown_in_bounds'][1]))
        self.assertTrue(bool(det['out_of_bounds'][2]))

        with tempfile.TemporaryDirectory() as td:
            p = save_esdf_grid_npz(grid, Path(td) / 'v2.npz')
            loaded = load_esdf_grid_npz(p)
            self.assertEqual(loaded.map_version_hash(), grid.map_version_hash())
            np.testing.assert_array_equal(loaded.backend_known_mask, bk)
            np.testing.assert_array_equal(loaded.camera_free_mask, cf)
            np.testing.assert_array_equal(loaded.camera_surface_band_mask, cb)

            # 测试输出保护守卫拒绝覆写只读目录或含 manifest.sha256 的冻结目录
            from launch.experiments.exp15_rgbd_mapping.common_15b import assert_safe_output_dir
            (Path(td) / 'manifest.sha256').write_text('dummy\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                assert_safe_output_dir(Path(td))
            with self.assertRaises(ValueError):
                assert_safe_output_dir(Path(td) / '20261223_141637_rgbd_mapping')
            with self.assertRaises(ValueError):
                assert_safe_output_dir(Path(td) / '20261224_073218_exp15def_offline_verify')
            with self.assertRaises(ValueError):
                assert_safe_output_dir(Path(td) / '20261224_092720_codex_review_def')


class TestExp15GHICounterexamplesAndSemantics(unittest.TestCase):
    def _make_synthetic_rgbd(self, hw: tuple[int, int] = (40, 40), depth_val: float = 0.80):
        K = np.array([[200.0, 0.0, 20.0], [0.0, 200.0, 20.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T_wo = np.eye(4, dtype=np.float64)
        # 相机位于 (0.2, 0.0, 0.65)，+Z 朝世界 +X
        T_wo[:3, 0] = [0.0, -1.0, 0.0]
        T_wo[:3, 1] = [0.0, 0.0, -1.0]
        T_wo[:3, 2] = [1.0, 0.0, 0.0]
        T_wo[:3, 3] = [0.20, 0.0, 0.65]
        depth_m = np.full(hw, depth_val, dtype=np.float32)
        valid_depth = np.ones(hw, dtype=bool)
        return depth_m, valid_depth, K, T_wo

    def test_15h_missing_evidence_gate_blocked_and_bound_validation_and_tamper(self) -> None:
        """15H 反例：三标量缺证据必拒、29/30 边界、错帧号/oracle/缺元数据/坏形状/全坏深度/不可信原帧与绑定篡改拦截。"""
        # 1) 缺证据三标量调用必须拒绝
        g_min = evaluate_perception_candidate_gate(
            target_found=True,
            match_status='detected_single',
            target_3d_points=30,
        )
        self.assertFalse(g_min['allow_target_exclusion_from_env'])
        self.assertFalse(g_min['eligible_for_candidate_generation'])

        depth_m, valid_depth, K, T_wo = self._make_synthetic_rgbd()
        base_meta = {
            'frame_id': 'f_unit_0',
            'target_class': 'bottle',
            'match_mode': 'broad',
            'match_status': 'detected_single',
            'target_found': True,
            'n_dedup_matched': 1,
            'backend': 'a1_yoloe',
        }
        m29 = np.zeros((40, 40), dtype=bool)
        m29[10, :29] = True
        m30 = np.zeros((40, 40), dtype=bool)
        m30[10, :30] = True

        # 2) 29 点拦截（零排除、零目标点，仍可保留有效环境深度）；30 点放行候选（不放行物理提交）
        r29 = validate_and_bind_frame_perception(
            expected_frame_id='f_unit_0', expected_target_class='bottle', expected_match_mode='broad',
            depth_m=depth_m, valid_depth=valid_depth, K=K, T_world_optical=T_wo,
            pred_target_mask=m29, pred_meta=base_meta, floor_z_m=0.50,
        )
        self.assertFalse(r29['allow_target_exclusion_from_env'])
        self.assertIsNone(r29['exclude_mask'])
        self.assertEqual(len(r29['target_points_w']), 0)
        self.assertTrue(r29['allow_env_depth_integration'])

        r30 = validate_and_bind_frame_perception(
            expected_frame_id='f_unit_0', expected_target_class='bottle', expected_match_mode='broad',
            depth_m=depth_m, valid_depth=valid_depth, K=K, T_world_optical=T_wo,
            pred_target_mask=m30, pred_meta=base_meta, floor_z_m=0.50,
        )
        self.assertTrue(r30['allow_target_exclusion_from_env'])
        self.assertEqual(len(r30['target_points_w']), 30)
        self.assertFalse(r30['gate']['eligible_for_physical_submission'])

        # 3) 合法绑定回验通过；掩膜篡改或伪造判定必抛 ValueError
        ver_ok = verify_bound_frame_decision(
            r30['bound_record'],
            expected_frame_id='f_unit_0', expected_target_class='bottle', expected_match_mode='broad',
            depth_m=depth_m, valid_depth=valid_depth, K=K, T_world_optical=T_wo,
            pred_target_mask=m30, pred_meta=base_meta, raise_on_mismatch=True,
        )
        self.assertTrue(ver_ok['verified'])

        with self.assertRaises(ValueError):
            verify_bound_frame_decision(
                r30['bound_record'],
                expected_frame_id='f_unit_0', expected_target_class='bottle', expected_match_mode='broad',
                depth_m=depth_m, valid_depth=valid_depth, K=K, T_world_optical=T_wo,
                pred_target_mask=np.roll(m30, 1, axis=0), pred_meta=base_meta, raise_on_mismatch=True,
            )

        # 4) oracle / 错帧号 / 缺元数据 / 坏掩膜形状 / 全坏深度 -> 均拒排且保留可信环境深度通道
        bad_cases = [
            (m30, {**base_meta, 'backend': 'oracle'}, depth_m, valid_depth),
            (m30, {**base_meta, 'frame_id': 'wrong'}, depth_m, valid_depth),
            (m30, {k: v for k, v in base_meta.items() if k != 'n_dedup_matched'}, depth_m, valid_depth),
            (np.ones((10, 10), dtype=bool), base_meta, depth_m, valid_depth),
            (m30, base_meta, np.full((40, 40), np.nan, dtype=np.float32), valid_depth),
        ]
        for mk, mt, dm, vd in bad_cases:
            rb = validate_and_bind_frame_perception(
                expected_frame_id='f_unit_0', expected_target_class='bottle', expected_match_mode='broad',
                depth_m=dm, valid_depth=vd, K=K, T_world_optical=T_wo,
                pred_target_mask=mk, pred_meta=mt, floor_z_m=0.50,
            )
            self.assertFalse(rb['allow_target_exclusion_from_env'])
            self.assertIsNone(rb['exclude_mask'])
            self.assertEqual(len(rb['target_points_w']), 0)
            self.assertTrue(rb['raw_frame_trusted'])

        # 5) 不可信原帧（深度与 valid_depth 形状不符或非正焦距）-> 整帧拒入建图
        bad_K = K.copy()
        bad_K[0, 0] = 0.0
        ru = validate_and_bind_frame_perception(
            expected_frame_id='f_unit_0', expected_target_class='bottle', expected_match_mode='broad',
            depth_m=depth_m, valid_depth=valid_depth, K=bad_K, T_world_optical=T_wo,
            pred_target_mask=m30, pred_meta=base_meta, floor_z_m=0.50,
        )
        self.assertFalse(ru['raw_frame_trusted'])
        self.assertFalse(ru['allow_env_depth_integration'])
        self.assertFalse(ru['allow_target_exclusion_from_env'])

    def test_15h_multiview_identity_conflict_stops_fusion(self) -> None:
        """15H 反例：多视选中空间分离实例时停止跨实例融合；空间一致时允许融合。"""
        depth_m, valid_depth, K, T_wo = self._make_synthetic_rgbd(hw=(80, 80), depth_val=1.0)
        K_big = np.array([[100.0, 0.0, 40.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        m_left = np.zeros((80, 80), dtype=bool)
        m_left[35:43, 5:13] = True   # 64 px at y_world > +0.27 m
        m_right = np.zeros((80, 80), dtype=bool)
        m_right[35:43, 67:75] = True  # 64 px at y_world < -0.27 m (> 54 cm apart!)
        meta0 = {'frame_id': 'v0', 'target_class': 'box', 'match_mode': 'broad', 'match_status': 'detected_single', 'target_found': True, 'n_dedup_matched': 1, 'backend': 'a1_yoloe'}
        meta1 = {**meta0, 'frame_id': 'v1'}

        r0 = validate_and_bind_frame_perception(
            expected_frame_id='v0', expected_target_class='box', expected_match_mode='broad',
            depth_m=depth_m, valid_depth=valid_depth, K=K_big, T_world_optical=T_wo,
            pred_target_mask=m_left, pred_meta=meta0, floor_z_m=0.50,
        )
        r1_far = validate_and_bind_frame_perception(
            expected_frame_id='v1', expected_target_class='box', expected_match_mode='broad',
            depth_m=depth_m, valid_depth=valid_depth, K=K_big, T_world_optical=T_wo,
            pred_target_mask=m_right, pred_meta=meta1, floor_z_m=0.50,
        )
        mv_bad = verify_multiview_target_identity([r0, r1_far])
        self.assertFalse(mv_bad['identity_confirmed'])
        self.assertEqual(mv_bad['action'], 'stop_cross_instance_fusion')

        r1_same = validate_and_bind_frame_perception(
            expected_frame_id='v1', expected_target_class='box', expected_match_mode='broad',
            depth_m=depth_m, valid_depth=valid_depth, K=K_big, T_world_optical=T_wo,
            pred_target_mask=m_left, pred_meta=meta1, floor_z_m=0.50,
        )
        mv_ok = verify_multiview_target_identity([r0, r1_same])
        self.assertTrue(mv_ok['identity_confirmed'])
        self.assertEqual(mv_ok['action'], 'allow_multiview_fusion')

    def test_15i_trilinear_strict_nonzero_corners_blocks_unknown_sentinel_bleed(self) -> None:
        """15I 反例：未知哨兵 +10 m 与已知负体素相邻时，正权重未知角点必拒为 NaN，零权重未知邻角不污染有效点。"""
        shape = (6, 6, 6)
        esdf = np.full(shape, 10.0, dtype=np.float32)
        obs = np.zeros(shape, dtype=bool)
        # x <= 2 全部已知且位于障碍内部 (-14.14 mm)，x >= 3 全部未知哨兵 (+10.0 m)
        obs[:3, :, :] = True
        esdf[:3, :, :] = -0.014142
        grid = UniformESDFGrid(
            name='b2_boundary_unit',
            esdf_m=esdf,
            observed_mask=obs,
            voxel_size_m=0.01,
            center_pose_wxyz=(1.0, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0),
            backend_known_mask=obs.copy(),
            camera_observed_mask=obs.copy(),
        )
        ijk = np.array([
            [2.0, 2.0, 2.0],    # 精确已知格点（零权重邻角未知 -> 严格有效）
            [2.0, 2.25, 2.0],   # 棱上 2 已知角点（x=3 邻角零权重 -> 严格有效）
            [2.0, 2.25, 2.25],  # 面上 4 已知角点（x=3 邻角零权重 -> 严格有效）
            [2.25, 2.0, 2.0],   # 偏移 2.5mm，x=3 权重 0.25 未知哨兵 -> raw=+2.489m 但 reliable=False, d=NaN!
            [3.0, 2.0, 2.0],    # 纯未知 -> reliable=False, d=NaN
            [-0.25, 2.0, 2.0],  # 图外 -> in_bounds=False, reliable=False
        ])
        pts_w = (ijk - 0.5 * (np.array(shape) - 1.0)) * 0.01 + np.array([1.0, 0.0, 0.6])
        det = grid.query_points_detailed(pts_w)
        self.assertTrue(bool(det['reliable'][0]))
        self.assertAlmostEqual(float(det['distances_m'][0]), -0.014142, places=5)
        self.assertTrue(bool(det['reliable'][1]))
        self.assertTrue(bool(det['reliable'][2]))

        # 关键反例点 [2.25, 2.0, 2.0]：原 nearest_observed=True 且 raw≈+2.489m，新严格判定必须拒绝！
        self.assertTrue(bool(det['nearest_observed'][3]))
        self.assertFalse(bool(det['reliable'][3]))
        self.assertTrue(bool(det['has_unknown_nonzero_corner'][3]))
        self.assertTrue(math.isnan(float(det['distances_m'][3])))
        self.assertGreater(float(det['raw_distances_m'][3]), 2.4)

        self.assertFalse(bool(det['reliable'][4]))
        self.assertTrue(math.isnan(float(det['distances_m'][4])))
        self.assertFalse(bool(det['in_bounds'][5]))
        self.assertTrue(bool(det['out_of_bounds'][5]))

    def test_15i_dynamic_current_vs_hist_evidence_masks_and_nodata_preservation(self) -> None:
        """15I 动态语义：历史累计与最近有效当前态分离，移走后当前态无重叠，无有效深度帧不误清。"""
        shape = (20, 12, 12)
        vs = 0.02
        center = (1.05, 0.0, 0.65)
        grid_tmp = UniformESDFGrid(
            name='dyn_unit',
            esdf_m=np.zeros(shape, dtype=np.float32),
            observed_mask=np.zeros(shape, dtype=bool),
            voxel_size_m=vs,
            center_pose_wxyz=(center[0], center[1], center[2], 1.0, 0.0, 0.0, 0.0),
        )
        centers_w = grid_tmp.voxel_centers_in_frame()
        K = np.array([[260.0, 0.0, 80.0], [0.0, 260.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T_wo = np.eye(4, dtype=np.float64)
        T_wo[:3, 0] = [0.0, -1.0, 0.0]
        T_wo[:3, 1] = [0.0, 0.0, -1.0]
        T_wo[:3, 2] = [1.0, 0.0, 0.0]
        T_wo[:3, 3] = [0.45, 0.0, 0.65]

        d_bg, v_bg = render_analytical_boxes_depth(
            boxes=[([1.22, 0.0, 0.65], [0.04, 0.50, 0.50])], K=K, T_world_optical=T_wo, image_hw=(120, 160),
        )
        d_box, v_box = render_analytical_boxes_depth(
            boxes=[([1.22, 0.0, 0.65], [0.04, 0.50, 0.50]), ([0.98, 0.0, 0.65], [0.08, 0.08, 0.08])],
            K=K, T_world_optical=T_wo, image_hw=(120, 160),
        )
        d_nodata = np.zeros_like(d_bg)
        v_nodata = np.zeros_like(v_bg)

        obs_m = np.zeros(shape, dtype=bool)
        hist_f = np.zeros(shape, dtype=bool)
        hist_b = np.zeros(shape, dtype=bool)
        cur_f = np.zeros(shape, dtype=bool)
        cur_b = np.zeros(shape, dtype=bool)
        common_kw = dict(
            camera_observed_mask=obs_m,
            camera_free_mask=hist_f,
            camera_surface_band_mask=hist_b,
            camera_current_free_mask=cur_f,
            camera_current_surface_band_mask=cur_b,
            voxel_centers_w=centers_w,
            K=K,
            T_world_optical=T_wo,
            depth_min_m=0.05,
            depth_max_m=2.5,
            truncation_distance_m=0.03,
        )
        # S1 背景 -> S2 盒出现 -> C3 无深度（必须原样保留）-> S3 移走背景重见 -> S4 无深度
        update_frustum_evidence_masks(depth_m=d_bg, valid_mask=v_bg, **common_kw)
        update_frustum_evidence_masks(depth_m=d_box, valid_mask=v_box, **common_kw)
        cur_f_s2, cur_b_s2 = cur_f.copy(), cur_b.copy()
        update_frustum_evidence_masks(depth_m=d_nodata, valid_mask=v_nodata, **common_kw)
        np.testing.assert_array_equal(cur_f, cur_f_s2)
        np.testing.assert_array_equal(cur_b, cur_b_s2)

        update_frustum_evidence_masks(depth_m=d_bg, valid_mask=v_bg, **common_kw)
        hist_overlap = hist_f & hist_b
        cur_overlap = cur_f & cur_b
        self.assertGreater(int(hist_overlap.sum()), 0)
        self.assertEqual(int(cur_overlap.sum()), 0)
        # 所有历史重叠格在 S3 当前态均已转为 current_free 且退出 current_surface_band
        self.assertEqual(int(cur_f[hist_overlap].sum()), int(hist_overlap.sum()))
        self.assertEqual(int(cur_b[hist_overlap].sum()), 0)

        # v3 无损序列化与哈希校验
        g_v3 = UniformESDFGrid(
            name='dyn_v3',
            esdf_m=np.full(shape, 0.1, dtype=np.float32),
            observed_mask=obs_m,
            voxel_size_m=vs,
            center_pose_wxyz=(center[0], center[1], center[2], 1.0, 0.0, 0.0, 0.0),
            backend_known_mask=obs_m.copy(),
            camera_observed_mask=obs_m.copy(),
            camera_free_mask=hist_f.copy(),
            camera_surface_band_mask=hist_b.copy(),
            camera_current_free_mask=cur_f.copy(),
            camera_current_surface_band_mask=cur_b.copy(),
        )
        with tempfile.TemporaryDirectory() as td:
            p = save_esdf_grid_npz(g_v3, Path(td) / 'v3.npz')
            loaded = load_esdf_grid_npz(p)
            self.assertEqual(loaded.map_version_hash(), g_v3.map_version_hash())
            np.testing.assert_array_equal(loaded.camera_current_free_mask, cur_f)
            np.testing.assert_array_equal(loaded.camera_current_surface_band_mask, cur_b)

    def test_15g_canonical_viewpoints_limit_audit_consistency(self) -> None:
        """15G 回归：公共表未改且正视 3 姿态均在舒适限位内，左右斜视仅 J4 超舒适限位但未超 URDF 硬限位。"""
        from mobile_manipulator.kinematics.chain import get_joint_limits_rad, load_arm_joint_limits
        from mobile_manipulator.tasks.shelf_scenarios import SHELF_VIEWPOINTS_Q_RAD

        lim_c = get_joint_limits_rad('comfort')
        lim_h = load_arm_joint_limits()
        for vn in ('SV_front_mid', 'SV_front_high', 'SV_front_low'):
            q = np.asarray(SHELF_VIEWPOINTS_Q_RAD[vn], dtype=np.float64)
            self.assertTrue(bool(np.all((q >= lim_c[:, 0] - 1e-4) & (q <= lim_c[:, 1] + 1e-4))), msg=vn)
            self.assertTrue(bool(np.all((q >= lim_h[:, 0] - 1e-4) & (q <= lim_h[:, 1] + 1e-4))), msg=vn)
        for vn in ('SV_left_oblique', 'SV_right_oblique'):
            q = np.asarray(SHELF_VIEWPOINTS_Q_RAD[vn], dtype=np.float64)
            bad_c = np.flatnonzero((q < lim_c[:, 0] - 1e-4) | (q > lim_c[:, 1] + 1e-4))
            self.assertEqual(bad_c.tolist(), [3], msg=f'{vn} expected only J4 violation')
            self.assertTrue(bool(np.all((q >= lim_h[:, 0] - 1e-4) & (q <= lim_h[:, 1] + 1e-4))), msg=vn)


if __name__ == '__main__':
    unittest.main()
