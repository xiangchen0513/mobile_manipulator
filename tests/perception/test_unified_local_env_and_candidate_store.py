"""纯 CPU 单元测试：覆盖任务 3A 统一局部环境建模、3D.1 统一抓取候选库、3D.2 质量诊断与 3D.3 HTML 可视化。"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.perception.grasp_candidate_store import (
    BasePoseEvaluationRecord,
    GraspCandidateIntrinsicRecord,
    GraspCandidateStore,
    make_base_pose_key,
)
from mobile_manipulator.perception.grasp_diagnostics import (
    compute_offline_gt_grasp_diagnostics,
    compute_online_grasp_diagnostics,
)
from mobile_manipulator.perception.observation_replay import (
    load_offline_gt_case,
    load_online_observation_case,
)
from mobile_manipulator.perception.unified_local_env import (
    VOXEL_OCC_STATIC,
    UnifiedLocalEnvironment,
)
from mobile_manipulator.perception.compound_geom_eval import load_exact_object_geometry
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPose6D
from mobile_manipulator.viz.grasp_scene_viewer_html import (
    build_scene_viewer_payload,
    write_interactive_grasp_viewer_html,
)


def _replay_case_dir(name: str) -> Path:
    return ROOT / 'generated' / 'experiments' / 'exp04_batch1_diag' / 'obs_replay_v1' / name


def test_unified_local_env_high_res_and_separated_occupancy():
    case_dir = _replay_case_dir('C06_shelf_mug_handle_side')
    assert case_dir.exists(), f'Missing replay case: {case_dir}'
    case = load_online_observation_case(case_dir)
    env = UnifiedLocalEnvironment.from_replay_case(case, n_views=2)

    raw_t = env.get_target_points(frame='world', resolution_m=None)
    ds4_t = env.get_target_points(frame='world', resolution_m=0.004)
    assert len(raw_t) > len(ds4_t) > 50, f'Expected raw > ds4 > 50, got {len(raw_t)}, {len(ds4_t)}'

    # 验证分离式占据栅格：同时兼容四态与五态（静态环境与动态障碍分离）
    assert env.local_grid is not None
    occ_det = env.occupancy_summary(detailed=True)
    assert occ_det['occ_target_ratio'] > 0.0
    assert occ_det['known_free_ratio'] > 0.0
    assert 0.0 <= occ_det['unknown_ratio'] <= 1.0
    assert abs(
        occ_det['unknown_ratio']
        + occ_det['known_free_ratio']
        + occ_det['occ_target_ratio']
        + occ_det['occ_dynamic_obstacle_ratio']
        + occ_det['occ_static_env_ratio']
        - 1.0
    ) < 0.01

    # 验证按需 TSDF 生成
    tsdf, origin_w, st = env.build_tsdf(size_m=0.30, resolution=40)
    grid = tsdf.get_grid()
    assert grid.shape == (1, 40, 40, 40)
    assert st['n_views_integrated'] == 2
    assert len(origin_w) == 3

    # 验证 cuRobo cuboid 导出和底盘平移/偏航一致性
    cub_0 = env.export_curobo_cuboids(base_pose_w=(0.28, 0.0, 0.0))
    cub_shift = env.export_curobo_cuboids(base_pose_w=(0.28, 0.10, math.radians(15.0)))
    assert len(cub_0) == len(cub_shift) > 0
    # 同一障碍物维度不变，仅 base_footprint 下位姿随 SE(2) 变化
    assert np.allclose(cub_0[0]['dims'], cub_shift[0]['dims'], atol=1e-6)
    assert not np.allclose(cub_0[0]['pose_wxyz'][:3], cub_shift[0]['pose_wxyz'][:3], atol=1e-4)


def test_multibase_synthetic_pose_history_and_consistency():
    """验证底盘发生平移 + 偏航旋转时，UnifiedLocalEnvironment 每帧记录各自底盘位姿且点云无缝对齐。"""
    case_dir = _replay_case_dir('C02_shelf_simple_box')
    case = load_online_observation_case(case_dir)
    env = UnifiedLocalEnvironment(
        static_fixture_shapes=case.static_fixture_shapes,
        floor_z_m=case.floor_z_m,
        shelf_front_edge_x=case.shelf_front_edge_x,
        shelf_clearance_m=case.shelf_clearance_m,
        retract_mode=case.retract_mode,
        target_class=case.target_class,
        initial_base_pose_w=case.base_pose_w,
    )
    bp0 = (0.28, 0.0, 0.0)
    bp1 = (0.33, 0.12, math.radians(-15.0))
    env.ingest_view(
        depth_m=case.views[0].depth_m, valid_depth=case.views[0].valid_depth,
        K=case.views[0].K, T_world_optical=case.views[0].T_world_optical,
        target_mask=case.views[0].target_mask, obstacle_mask=case.views[0].obstacle_mask,
        base_pose_w=bp0, view_name='v0_bp0',
    )
    env.ingest_view(
        depth_m=case.views[1].depth_m, valid_depth=case.views[1].valid_depth,
        K=case.views[1].K, T_world_optical=case.views[1].T_world_optical,
        target_mask=case.views[1].target_mask, obstacle_mask=case.views[1].obstacle_mask,
        base_pose_w=bp1, view_name='v1_bp1',
    )
    assert env.base_poses_world() == (bp0, bp1)
    assert env.latest_base_pose_w == bp1
    cons = env.evaluate_multiview_consistency()
    assert cons['max_base_translation_mm'] > 120.0
    assert abs(cons['max_base_yaw_delta_deg'] - 15.0) < 0.2
    assert cons['pairwise_overlap_alignment'][0]['overlap_median_mm'] < 5.0


def test_candidate_store_decoupling_diagnostics_and_html():
    case_dir = _replay_case_dir('C02_shelf_simple_box')
    case = load_online_observation_case(case_dir)
    gt = load_offline_gt_case(case_dir)
    env = UnifiedLocalEnvironment.from_replay_case(case, n_views=2)

    t_pts = env.get_target_points(frame='world', resolution_m=None)
    gc = np.median(t_pts, axis=0)
    grasp = GraspPose6D(
        grasp_center_w=(float(gc[0]), float(gc[1]), float(gc[2])),
        approach_dir_w=(0.7071, 0.0, -0.7071),
        closing_axis_w=(0.0, 1.0, 0.0),
        grasp_width_m=0.060,
        pregrasp_opening_m=0.084,
        tcp_offset_z_m=0.142,
    )
    od = compute_online_grasp_diagnostics(grasp, env)
    assert od['diagnostic_source'] == 'online_observable'
    assert od['cavity_target_points'] > 0
    assert 'cavity_unknown_ratio' in od

    from mobile_manipulator.scene.scene_cfg import get_scene_cfg
    cfg = get_scene_cfg(case.scene_name)
    gt_geom = load_exact_object_geometry(cfg.spec(gt.target_object))
    T_gt = pose_matrix(gt.gt_target_pos, gt.gt_target_quat)
    gd = compute_offline_gt_grasp_diagnostics(
        grasp, gt_target_geom=gt_geom, T_world_gt_target=T_gt, floor_z_m=case.floor_z_m,
    )
    assert gd['diagnostic_source'] == 'offline_gt_exact_geom'
    assert gd['effective_clamping_depth_mm'] > 0.0

    # 验证候选库严格解耦：同一候选在底盘位姿 A IK 失败绝不被删除，可在底盘位姿 B 记为 planned_ok
    store = GraspCandidateStore()
    rec = GraspCandidateIntrinsicRecord.from_grasp_pose(
        candidate_id='C02_2v__test__0001',
        method='test_method',
        method_version='v1',
        method_params={'mode': 'unit'},
        source_subbranch='test',
        case_id=case.case_id,
        scene_name=case.scene_name,
        n_views_used=2,
        views_used=[v.view_name for v in case.views],
        obs_base_pose_w=case.base_pose_w,
        grasp=grasp,
        raw_score=0.92,
        raw_rank=1,
        online_diagnostics=od,
        offline_gt_diagnostics=gd,
    )
    store.add_candidate(rec)
    bp_a = (0.10, 0.0, 0.0)
    bp_b = (0.28, 0.0, 0.0)
    store.add_evaluation(BasePoseEvaluationRecord(
        candidate_id=rec.candidate_id,
        base_pose_key=make_base_pose_key(bp_a),
        base_pose_w=list(bp_a),
        planner_name='self_dls',
        eval_status='base_ik_unreachable',
        failure_stage='L2_ik',
        reject_reason='ik_out_of_reach',
        ik_feasible=False,
    ))
    store.add_evaluation(BasePoseEvaluationRecord(
        candidate_id=rec.candidate_id,
        base_pose_key=make_base_pose_key(bp_b),
        base_pose_w=list(bp_b),
        planner_name='curobo_v2',
        eval_status='planned_ok',
        ik_feasible=True,
        flipped_180=False,
        min_joint_margin_deg=24.5,
    ))

    with tempfile.TemporaryDirectory() as tmp:
        sdir = store.save(Path(tmp) / 'store')
        loaded = GraspCandidateStore.load(sdir)
        assert len(loaded.candidates) == 1
        assert len(loaded.get_evaluations_for_candidate(rec.candidate_id)) == 2
        assert len(loaded.query_candidates(eval_status='base_ik_unreachable')) == 1
        assert len(loaded.query_candidates(eval_status='planned_ok')) == 1

        # 验证独立 HTML 导出
        payload = build_scene_viewer_payload(
            env,
            list(loaded.candidates.values()),
            list(loaded.evaluations.values()),
            title='Unit Test Viewer',
            case_meta=dict(case_id=case.case_id, n_views=2),
        )
        html_p = write_interactive_grasp_viewer_html(Path(tmp) / 'viewer.html', payload, bundle_local_js=False)
        txt = html_p.read_text(encoding='utf-8')
        assert 'C02_2v__test__0001' in txt
        assert 'Plotly.react' in txt


import unittest


class UnifiedLocalEnvAndCandidateStoreTests(unittest.TestCase):
    def test_unified_local_env_high_res_and_separated_occupancy(self) -> None:
        test_unified_local_env_high_res_and_separated_occupancy()

    def test_multibase_synthetic_pose_history_and_consistency(self) -> None:
        test_multibase_synthetic_pose_history_and_consistency()

    def test_candidate_store_decoupling_diagnostics_and_html(self) -> None:
        test_candidate_store_decoupling_diagnostics_and_html()


if __name__ == '__main__':
    test_unified_local_env_high_res_and_separated_occupancy()
    test_multibase_synthetic_pose_history_and_consistency()
    test_candidate_store_decoupling_diagnostics_and_html()
    print('ALL_UNIT_TESTS_PASSED')
