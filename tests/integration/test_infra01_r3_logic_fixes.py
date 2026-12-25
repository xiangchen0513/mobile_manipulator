"""R3.1–R3.8 公共逻辑缺陷修复专项回归与反例测试（纯 CPU，标准 Python 与 python3 -O -B 双通）。

覆盖：
- R3.1 候选库 query_candidates 任意独立/组合筛选、同一评估记录同满足约束、obs_identity 向后兼容；
- R3.2 自研规划失败原因分阶段细分（含 exp14 冻结 C06 b1 rank 1 复算对照，原可行性裁决不变）；
- R3.3 独立核验完整性（无 validator 纯运动学模式、closing_sweep 跳过、缺失各段校验、非法/非有限持物代理、货架缺段、非法 retract_mode）；
- R3.4 严格执行入口与命令回执防误用（target_generated != succeeded、stale/superseded/cancelled/timed_out/rejected/safety_stopped/missing_receipt、plan.valid=False、shelf_extract 缺段不回退 vertical、一致性检查）；
- R3.5 固定底盘 6 形状外部静态碰撞与机械臂自碰撞分离（4 格对照、臂姿无关、INPUT_INVALID 优先、空静障声明、底轮-地面不误报、S5/S6b 明确仍未覆盖）；
- R3.6 接触审计对象激活态区分 + 严格逐拍事后评测（覆盖 exp21E 复核全部 6 项反例 + 邻物位移/旋转 + 四维解耦）；
- R3.7 感知输入隔离（真实网络拒收仿真上下文、显式 valid_depth 求交、失败保留障碍）+ 舒适观察视点档位（保留经典表不变与 XARM6_COMFORT_LIMITS_DEG 不变）；
- R3.8 统一实验输入绑定与数据来源校验（覆盖全部 8 类反例：重复 4 次、少 1 条、多 1 条、静障清空、其他站位、地图/帧序变化、起点变化、正常失败候选不被误判数据损坏）。
"""
from __future__ import annotations

import json
import math
from types import SimpleNamespace
import unittest

import numpy as np

from mobile_manipulator.contracts.grasp_types import (
    GraspPose6D,
    TrajectoryPlan,
    ValidationResult,
    assess_trajectory_plan_completeness,
)
from mobile_manipulator.evaluation.contact_audit import (
    StrictActivatedContactRecorder,
    StrictPhaseContactRecorder,
)
from mobile_manipulator.evaluation.provenance_binding import (
    build_episode_provenance_manifest,
    validate_episode_stage_binding,
)
from mobile_manipulator.evaluation.strict_episode_eval import (
    evaluate_strict_episode_posthoc,
)
from mobile_manipulator.grasping.candidate_store import (
    BasePoseEvaluationRecord,
    GraspCandidateIntrinsicRecord,
    GraspCandidateStore,
    make_base_pose_key,
    make_global_candidate_id,
)
from mobile_manipulator.grasping.interface import build_online_held_proxy_from_points
from mobile_manipulator.kinematics.chain import XARM6_COMFORT_LIMITS_DEG, get_joint_limits_rad
from mobile_manipulator.perception.capture.online_replay import (
    build_fusion_and_obs_from_replay,
    load_online_observation_case,
)
from mobile_manipulator.perception.segmentation import (
    build_segmenter_context,
    validate_online_segmenter_context,
)
from mobile_manipulator.perception.segmenter import OracleSegmenter
from mobile_manipulator.perception.segmenters.base import (
    InstanceDetection,
    resolve_target_and_obstacle_masks,
)
from mobile_manipulator.planning.base_static_collision import (
    check_arm_self_collision_only,
    check_fixed_base_external_and_arm_self,
    check_fixed_base_external_static_only,
    merge_verifier_with_base_static_check,
)
from mobile_manipulator.planning.grasp_planners import SelfGraspPlannerAdapter
from mobile_manipulator.planning.self_grasp_planner import GraspPlanner6D
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT
from mobile_manipulator.scene.unified_shelf_scene import UnifiedShelfSceneCfg
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    build_observed_box_shape,
    build_static_fixture_shapes,
)
from mobile_manipulator.sim.commands import (
    InProcessCommands,
    is_command_arrived,
    is_command_terminal_failure,
)
from mobile_manipulator.tasks.shelf_scenarios import (
    SHELF_COMFORT_VIA_Q_RAD,
    SHELF_VIEWPOINTS_COMFORT_Q_RAD,
    SHELF_VIEWPOINTS_Q_RAD,
    get_shelf_viewpoints,
)
from mobile_manipulator.tasks.strict_grasp_executor import (
    move_arm_tracked_strict,
    validate_plan_for_strict_execution,
)


def _sample_grasp(*, retract_mode: str = 'shelf_extract', label: str = 'g') -> GraspPose6D:
    return GraspPose6D(
        grasp_center_w=(1.05, 0.0, 0.56),
        approach_dir_w=(1.0, 0.0, 0.0),
        closing_axis_w=(0.0, 1.0, 0.0),
        grasp_width_m=0.056,
        pregrasp_opening_m=0.080,
        tcp_offset_z_m=0.148,
        retract_mode=retract_mode,
        label=label,
    )


class TestR31CandidateStore(unittest.TestCase):
    def test_query_candidates_independent_and_same_record_combinations(self) -> None:
        store = GraspCandidateStore()
        g_a = _sample_grasp(label='a')
        g_b = _sample_grasp(label='b')
        bp1 = make_base_pose_key((0.28, 0.0, 0.0))
        bp2 = make_base_pose_key((0.36, 0.12, 0.0))

        # 候选 1：curobo @ bp1 planned_ok; self @ bp2 base_ik_unreachable
        cid1 = make_global_candidate_id('C06', 2, 'edgegrasp_std', 'cand_0')
        # 候选 2：未评价候选
        cid2 = make_global_candidate_id('C06', 2, 'edgegrasp_std', 'cand_1')
        # 候选 3：相同局部 ID、不同场景 C10，且多分支多翻转
        cid3 = make_global_candidate_id('C10', 2, 'edgegrasp_std', 'cand_0')
        # 候选 4：offline_probe
        cid4 = make_global_candidate_id('C06', 2, 'probe', 'cand_0')

        for cid, case_id, probe in ((cid1, 'C06', False), (cid2, 'C06', False), (cid3, 'C10', False), (cid4, 'C06', True)):
            store.add_candidate(GraspCandidateIntrinsicRecord.from_grasp_pose(
                candidate_id=cid, method='edgegrasp_std', method_version='v1', method_params={},
                source_subbranch='std', case_id=case_id, scene_name='shelf35', n_views_used=2,
                views_used=['O', 'F1'], obs_base_pose_w=(0.28, 0.0, 0.0), grasp=g_a if cid != cid3 else g_b,
                raw_score=0.9, raw_rank=1, is_offline_probe=probe,
            ))

        store.add_evaluation(BasePoseEvaluationRecord(
            candidate_id=cid1, base_pose_key=bp1, base_pose_w=[0.28, 0.0, 0.0],
            planner_name='curobo', eval_status='planned_ok', flipped_180=False, branch_id='b0',
        ))
        store.add_evaluation(BasePoseEvaluationRecord(
            candidate_id=cid1, base_pose_key=bp2, base_pose_w=[0.36, 0.12, 0.0],
            planner_name='self_6d', eval_status='base_ik_unreachable', flipped_180=True, branch_id='b1',
        ))
        store.add_evaluation(BasePoseEvaluationRecord(
            candidate_id=cid3, base_pose_key=bp2, base_pose_w=[0.36, 0.12, 0.0],
            planner_name='curobo', eval_status='planned_ok', flipped_180=True, branch_id='b0',
        ))
        store.add_evaluation(BasePoseEvaluationRecord(
            candidate_id=cid4, base_pose_key=bp1, base_pose_w=[0.28, 0.0, 0.0],
            planner_name='curobo', eval_status='planned_ok', flipped_180=False,
        ))

        # 仅按 planner_name 查询（原 bug 会静默忽略并返回未评价的 cid2！）
        q_curobo = [r.candidate_id for r in store.query_candidates(planner_name='curobo')]
        self.assertEqual(sorted(q_curobo), sorted([cid1, cid3]))
        self.assertNotIn(cid2, q_curobo)
        self.assertNotIn(cid4, q_curobo)  # offline_probe 排除

        # 仅按 base_pose_key 查询
        q_bp1 = [r.candidate_id for r in store.query_candidates(base_pose_key=bp1)]
        self.assertEqual(q_bp1, [cid1])

        # 仅按 eval_status 查询
        q_unreach = [r.candidate_id for r in store.query_candidates(eval_status='base_ik_unreachable')]
        self.assertEqual(q_unreach, [cid1])

        # 跨记录组合反例：cid1 在 bp1 用 curobo，在 bp2 用 self_6d；绝不可匹配 (planner='curobo', base_pose_key=bp2)！
        q_cross = [r.candidate_id for r in store.query_candidates(planner_name='curobo', base_pose_key=bp2)]
        self.assertEqual(q_cross, [cid3])
        self.assertNotIn(cid1, q_cross)

        # 三条件同时满足（且 offline_probe 可显式放开）
        q_with_probe = [
            r.candidate_id for r in store.query_candidates(
                planner_name='curobo', base_pose_key=bp1, eval_status='planned_ok', exclude_offline_probes=False,
            )
        ]
        self.assertEqual(sorted(q_with_probe), sorted([cid1, cid4]))

    def test_make_global_candidate_id_backward_compat_and_obs_identity(self) -> None:
        old_id = make_global_candidate_id('C06', 2, 'edgegrasp_std', 'cand_0')
        self.assertEqual(old_id, 'C06__2v__edgegrasp_std__cand_0')
        id_obs_a = make_global_candidate_id('C06', 2, 'edgegrasp_std', 'cand_0', obs_identity='runA_OF1')
        id_obs_b = make_global_candidate_id('C06', 2, 'edgegrasp_std', 'cand_0', obs_identity='runB_OF1')
        self.assertNotEqual(id_obs_a, id_obs_b)
        self.assertNotEqual(id_obs_a, old_id)


class TestR32AndR33PlannerDiagnosticsAndCompleteness(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = UnifiedShelfSceneCfg(shelf_clearance_m=0.35, include_side_walls=True, include_back_wall=True)
        self.static_shapes = build_static_fixture_shapes(self.cfg)
        self.validator = UsdCollisionValidator.from_observed_scene(self.static_shapes, [])
        self.planner = GraspPlanner6D(table_height_m=self.cfg.shelf_floor_height)
        self.q_home = np.array([-0.0698, -1.6406, -0.0454, -0.0087, 1.6965, -0.0401], dtype=np.float64)
        self.base = (0.28, 0.0, 0.0)
        self.grasp = _sample_grasp()
        pts = np.array([
            [1.012, -0.028, 0.502],
            [1.088, 0.028, 0.595],
            [1.050, 0.0, 0.548],
        ], dtype=np.float64)
        self.t_spec, self.T_t, _ = build_online_held_proxy_from_points(pts, floor_z_m=self.cfg.shelf_floor_height)

    def test_r32_exp14_c06_b1_rank1_stage_diagnostics_and_decision_preserved(self) -> None:
        exp14_path = (
            MOBILE_MANIPULATOR_ROOT
            / 'generated/experiments/exp14_fixed_observation_base/20261222_181525_fixed_obs_base/exp14_candidates_and_plans.json'
        )
        obs_dir = MOBILE_MANIPULATOR_ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1/C06_shelf_mug_handle_side'
        if not exp14_path.is_file() or not obs_dir.is_dir():
            self.skipTest('exp14 frozen inputs not present')

        d = json.loads(exp14_path.read_text(encoding='utf-8'))
        g = d['groups']['C06_2v_edgegrasp_cached']
        cands = {c['candidate_id']: c for c in g['candidates']}
        pc = next(x for x in g['unique_plan_calls'] if x['base_label'] == 'b1' and x['pre_rank'] == 1)
        c = cands[pc['candidate_id']]
        case = load_online_observation_case(obs_dir, max_views=2)
        built = build_fusion_and_obs_from_replay(case)
        t_spec, T_t, _ = build_online_held_proxy_from_points(built['obs'].target_points_w, floor_z_m=case.floor_z_m)
        grasp = GraspPose6D(
            grasp_center_w=tuple(c['world_grasp_center_m']),
            approach_dir_w=tuple(c['world_approach_dir']),
            closing_axis_w=tuple(c['world_closing_dir']),
            grasp_width_m=float(c['grasp_width_mm']) / 1000.0,
            pregrasp_opening_m=float(c['pregrasp_opening_mm']) / 1000.0,
            tcp_offset_z_m=float(c['tcp_offset_z_m']),
            pregrasp_backoff_m=float(c['pregrasp_backoff_m']),
            extract_clear_x_m=float(c['extract_clear_x_m']),
            retract_mode='shelf_extract',
        )
        plan = GraspPlanner6D(table_height_m=case.floor_z_m).plan(
            case.q_start_canon, grasp, tuple(pc['base_pose_w']),
            validator=built['online_validator'], scene_body_poses={},
            target_object_spec=t_spec, target_world_pose=T_t,
            early_exit=True, allowed_flips=tuple(pc['allowed_flips_input']),
            require_held_object_check=True,
        )
        # 历史可行性裁决与兼容 reason 保持 100% 不变
        self.assertEqual(plan.valid, pc['plan_valid'])
        self.assertEqual(plan.reason, pc['plan_reason'])
        # 新增分阶段诊断准确指出 flip=True 已通过抓取/预抓/微抬 IK 并在抽出第 12/14 步失败！
        self.assertEqual(plan.failure_stage_detail, 'extract_ik_failed')
        self.assertEqual(len(plan.flip_diagnostics), 2)
        fl_true = next(fd for fd in plan.flip_diagnostics if fd['flipped_180'] is True)
        self.assertTrue(fl_true['grasp_ik_ok'])
        self.assertTrue(fl_true['pregrasp_ik_ok'])
        self.assertTrue(fl_true['micro_lift_ik_ok'])
        self.assertEqual(fl_true['failure_stage'], 'extract_ik_failed')
        self.assertEqual(fl_true['extract_failed_step_index'], 12)

    def test_r33_completeness_distinguishes_kinematic_only_skipped_and_invalid_inputs(self) -> None:
        # 1) 完整正例：有 validator + closing sweep + held proxy -> 全部通过
        p_ok = self.planner.plan(
            self.q_home, self.grasp, self.base,
            validator=self.validator, scene_body_poses={},
            target_object_spec=self.t_spec, target_world_pose=self.T_t,
            require_held_object_check=True, check_closing_sweep=True,
        )
        self.assertTrue(p_ok.valid)
        self.assertTrue(p_ok.kinematic_plan_generated)
        self.assertTrue(p_ok.validations_complete)
        self.assertTrue(p_ok.validations_passed)
        self.assertTrue(p_ok.independent_audit_valid)
        self.assertTrue(p_ok.eligible_for_execution)

        # 2) 无 validator 纯运动学诊断模式：保留全部航点，但绝不冒充 valid=True 或 independent_audit_valid=True
        p_kin = self.planner.plan(self.q_home, self.grasp, self.base, validator=None)
        self.assertFalse(p_kin.valid)
        self.assertTrue(p_kin.kinematic_plan_generated)
        self.assertIsNotNone(p_kin.q_grasp)
        self.assertIsNotNone(p_kin.q_micro_lift)
        self.assertGreater(len(p_kin.q_extract_waypoints), 0)
        self.assertFalse(p_kin.validations_complete)
        self.assertFalse(p_kin.independent_audit_valid)
        self.assertFalse(p_kin.eligible_for_execution)
        self.assertEqual(p_kin.failure_stage_detail, 'unverified_kinematic_only')

        # 3) 跳过 closing_sweep：不再伪造 ValidationResult(True, 10.0, ...)
        p_noclose = self.planner.plan(
            self.q_home, self.grasp, self.base,
            validator=self.validator, scene_body_poses={},
            target_object_spec=self.t_spec, target_world_pose=self.T_t,
            require_held_object_check=True, check_closing_sweep=False,
        )
        self.assertIsNone(p_noclose.closing_validation)
        self.assertFalse(p_noclose.valid)
        self.assertFalse(p_noclose.independent_audit_valid)
        self.assertFalse(p_noclose.eligible_for_execution)

        # 4) held_object_checked=False（即使 require_held_object_check=False）：绝不可冒充 independent_audit_valid=True
        p_noheld = self.planner.plan(
            self.q_home, self.grasp, self.base,
            validator=self.validator, scene_body_poses={},
            target_object_spec=None, target_world_pose=None,
            require_held_object_check=False, check_closing_sweep=True,
        )
        self.assertFalse(p_noheld.held_object_checked)
        self.assertFalse(p_noheld.independent_audit_valid)
        self.assertFalse(p_noheld.eligible_for_execution)

        # 5) 非法 retract_mode 与非有限持物代理
        g_bad_mode = _sample_grasp(retract_mode='sideways_teleport')
        p_bad_mode = self.planner.plan(self.q_home, g_bad_mode, self.base, validator=self.validator, scene_body_poses={})
        self.assertFalse(p_bad_mode.valid)
        self.assertEqual(p_bad_mode.failure_stage_detail, 'invalid_input')

        T_nan = np.eye(4, dtype=np.float64)
        T_nan[0, 3] = float('nan')
        p_nan_held = self.planner.plan(
            self.q_home, self.grasp, self.base,
            validator=self.validator, scene_body_poses={},
            target_object_spec=self.t_spec, target_world_pose=T_nan,
        )
        self.assertFalse(p_nan_held.valid)
        self.assertEqual(p_nan_held.failure_stage_detail, 'invalid_input')

        # 6) 货架模式缺 q_micro_lift / q_extract_waypoints 或缺失单项校验时，completeness 必拒
        partial_plan = TrajectoryPlan(
            valid=True, reason='ok',
            q_transit=p_ok.q_transit, q_pregrasp=p_ok.q_pregrasp, q_grasp=p_ok.q_grasp, q_lift=p_ok.q_lift,
            flipped_180=p_ok.flipped_180, tcp_pos_err_m=0.001, tcp_rot_err_deg=0.5,
            min_joint_margin_deg=10.0, sigma_min_6d=0.1,
            pregrasp_validation=p_ok.pregrasp_validation,
            approach_validation=p_ok.approach_validation,
            closing_validation=p_ok.closing_validation,
            extract_validation=None,  # 缺失 extract_validation
            retract_mode='shelf_extract',
            q_micro_lift=None,        # 缺失微抬段
            q_extract_waypoints=(),   # 缺失抽出段
            held_object_checked=True,
        )
        comp = assess_trajectory_plan_completeness(partial_plan)
        self.assertFalse(comp['independent_audit_valid'])
        self.assertFalse(comp['eligible_for_execution'])
        self.assertIn('shelf_extract_missing_q_micro_lift', comp['blocking_reasons'])
        self.assertIn('extract_validation_missing', comp['blocking_reasons'])

        # 7) SelfGraspPlannerAdapter 绝不把 validator=None 当作 independent_audit_valid=True
        adapter = SelfGraspPlannerAdapter(table_height_m=self.cfg.shelf_floor_height)
        res_unv = adapter.plan_grasp(self.q_home, self.grasp, self.base, validator=None)  # type: ignore[arg-type]
        self.assertFalse(res_unv.independent_audit_valid)
        self.assertFalse(res_unv.eligible_for_execution)


class TestR34StrictExecutionGuards(unittest.TestCase):
    def test_validate_plan_for_strict_execution_rejects_all_misuse_cases(self) -> None:
        cfg = UnifiedShelfSceneCfg(shelf_clearance_m=0.35, include_side_walls=True, include_back_wall=True)
        val = UsdCollisionValidator.from_observed_scene(build_static_fixture_shapes(cfg), [])
        planner = GraspPlanner6D(table_height_m=cfg.shelf_floor_height)
        q_home = np.array([-0.0698, -1.6406, -0.0454, -0.0087, 1.6965, -0.0401], dtype=np.float64)
        base = (0.28, 0.0, 0.0)
        grasp = _sample_grasp()
        pts = np.array([[1.012, -0.028, 0.502], [1.088, 0.028, 0.595], [1.050, 0.0, 0.548]])
        t_spec, T_t, _ = build_online_held_proxy_from_points(pts, floor_z_m=cfg.shelf_floor_height)

        p_ok = planner.plan(
            q_home, grasp, base, validator=val, scene_body_poses={},
            target_object_spec=t_spec, target_world_pose=T_t, require_held_object_check=True,
        )
        # 完整一致计划通过
        chk_ok = validate_plan_for_strict_execution(
            p_ok, grasp, actual_q_start=q_home, expected_q_start=q_home,
            expected_allowed_flips=(p_ok.flipped_180,), expected_pregrasp_opening_m=grasp.resolved_pregrasp_opening_m(),
            ik_solver=planner.ik, base_pose=base,
        )
        self.assertTrue(chk_ok['valid'], chk_ok)

        # 反例：起点不一致 / 翻转不在允许集合 / 预开口不一致 / plan.valid=False / 货架缺段
        chk_q = validate_plan_for_strict_execution(p_ok, grasp, actual_q_start=q_home + 0.3, expected_q_start=q_home)
        self.assertFalse(chk_q['valid'])
        chk_flip = validate_plan_for_strict_execution(p_ok, grasp, expected_allowed_flips=(not p_ok.flipped_180,))
        self.assertFalse(chk_flip['valid'])
        chk_open = validate_plan_for_strict_execution(p_ok, grasp, expected_pregrasp_opening_m=0.040)
        self.assertFalse(chk_open['valid'])
        p_invalid = TrajectoryPlan(**{**p_ok.__dict__, 'valid': False, 'reason': 'forced_invalid'})
        self.assertFalse(validate_plan_for_strict_execution(p_invalid, grasp)['valid'])
        p_no_ext = TrajectoryPlan(**{**p_ok.__dict__, 'q_micro_lift': None, 'q_extract_waypoints': ()})
        self.assertFalse(validate_plan_for_strict_execution(p_no_ext, grasp)['valid'])

    def test_move_arm_tracked_strict_rejects_target_generated_and_all_failure_statuses(self) -> None:
        class _MockRT:
            def __init__(self, status_seq, *, raise_keyerror=False):
                self.dt = 0.05
                self.steps = 0
                self._q = np.zeros(6, dtype=np.float64)
                self.contact_safety = SimpleNamespace(state='NORMAL')
                self._seq = list(status_seq)
                self._raise_ke = raise_keyerror
                self._idx = 0

            def safety_ticket(self):
                return (1, 0)

            def actual_arm_q(self):
                return self._q.copy()

            def submit_arm_target(self, q, **kwargs):
                self._tgt = np.asarray(q, dtype=np.float64)
                return 7

            def step(self, render=False):
                self.steps += 1
                next_st = self._seq[min(self._idx, len(self._seq) - 1)] if self._seq else ''
                if next_st == 'succeeded':
                    self._q = self._tgt.copy()
                return {'step': self.steps}

            def command_result(self, cid):
                if self._raise_ke:
                    raise KeyError(cid)
                st = self._seq[min(self._idx, len(self._seq) - 1)]
                self._idx += 1
                if st == 'succeeded':
                    return {'id': cid, 'status': 'succeeded', 'actual_at_target': True}
                return {'id': cid, 'status': st, 'actual_at_target': False}

        # 1) target_generated 绝不可判为成功！
        rt_tg = _MockRT(['target_generated'])
        ok, rsn, _ = move_arm_tracked_strict(rt_tg, [0.1] * 6, timeout_s=0.1, settle_steps=2)
        self.assertFalse(ok)
        self.assertEqual(rsn, 'target_generated_not_arrived')

        # 2) 所有终态失败与回执缺失必立即中止
        for bad_st in ('stale', 'superseded', 'cancelled', 'timed_out', 'rejected', 'safety_stopped'):
            rt_bad = _MockRT([bad_st])
            ok, rsn, _ = move_arm_tracked_strict(rt_bad, [0.1] * 6, timeout_s=1.0, settle_steps=2)
            self.assertFalse(ok, msg=f'status={bad_st} should abort')
        rt_ke = _MockRT([], raise_keyerror=True)
        ok, rsn, _ = move_arm_tracked_strict(rt_ke, [0.1] * 6, timeout_s=1.0, settle_steps=2)
        self.assertFalse(ok)
        self.assertEqual(rsn, 'missing_receipt')

        # 3) 仅真实 succeeded + actual_at_target=True + 实际反馈到位才成功
        rt_ok = _MockRT(['executing', 'succeeded'])
        ok, rsn, _ = move_arm_tracked_strict(rt_ok, [0.1] * 6, timeout_s=1.0, settle_steps=2)
        self.assertTrue(ok)
        self.assertEqual(rsn, 'ok')
        self.assertFalse(is_command_arrived({'status': 'target_generated', 'actual_at_target': False}))
        self.assertTrue(is_command_terminal_failure({'status': 'rejected'})[0])
        self.assertTrue(is_command_terminal_failure(None)[0])


class TestR35BaseStaticCollisionPublic(unittest.TestCase):
    def test_four_quadrants_wheel_ground_empty_static_and_input_invalid_priority(self) -> None:
        cfg = UnifiedShelfSceneCfg(shelf_clearance_m=0.35, include_side_walls=True, include_back_wall=True)
        static_clean = build_static_fixture_shapes(cfg)
        base_pose = (0.32, 0.0, 0.0)
        q_ok = np.array([-0.0698, -1.6406, -0.0454, -0.0087, 1.6965, -0.0401], dtype=np.float64)
        q_self_ce = np.array([0.129401849, 0.538019702, -1.140624484, -0.196062899, 1.920113203, -1.394980571], dtype=np.float64)
        # 故意放一个穿透底盘原生 Cube 车体的已知静态障碍
        base_hit_box = build_observed_box_shape(
            'test_base_hit_static', (0.20, -0.10, 0.04), (0.40, 0.10, 0.12),
        )
        static_hit = [*static_clean, base_hit_box]
        # 合法支撑地面（顶面恰好在 z = 0.0 m，与 4 个车轮接触，绝不可误判碰撞）
        ground_shape = {
            'path': '/World/Ground/Plane', 'body': '', 'type': 'Cube', 'is_static': True,
            'pos': [0.0, 0.0, 0.0], 'quat': [1.0, 0.0, 0.0, 0.0],
            'local_min': [-5.0, -5.0, -0.10], 'local_max': [5.0, 5.0, 0.0],
        }

        # 1) 无碰正常例 + 合法地面不误报车轮碰撞
        res_00 = check_fixed_base_external_and_arm_self(
            base_pose_w=base_pose, q_traj_or_single_rad=q_ok, finger_gap_m=0.08,
            static_fixture_shapes=[*static_clean, ground_shape],
        )
        self.assertTrue(res_00['base_external']['base_external_ok'], res_00['base_external'])
        self.assertEqual(res_00['base_external']['n_base_shapes_checked'], 6)
        self.assertEqual(len(res_00['base_external']['excluded_wheel_ground_pairs']), 4)
        self.assertTrue(res_00['arm_self']['arm_self_ok'])

        # 2) q_self_ce 自碰但底盘外部不碰（严格独立于臂姿！）
        res_01 = check_fixed_base_external_and_arm_self(
            base_pose_w=base_pose, q_traj_or_single_rad=q_self_ce, finger_gap_m=0.08,
            static_fixture_shapes=static_clean,
        )
        self.assertTrue(res_01['base_external']['base_external_ok'])
        self.assertFalse(res_01['arm_self']['arm_self_ok'])
        self.assertEqual(res_01['combined_veto']['veto_sources'], ['arm_self_collision'])

        # 3) 底盘外部穿透但不自碰
        res_10 = check_fixed_base_external_and_arm_self(
            base_pose_w=base_pose, q_traj_or_single_rad=q_ok, finger_gap_m=0.08,
            static_fixture_shapes=static_hit,
        )
        self.assertFalse(res_10['base_external']['base_external_ok'])
        self.assertTrue(res_10['arm_self']['arm_self_ok'])
        self.assertEqual(res_10['combined_veto']['veto_sources'], ['base_external_static_collision'])

        # 4) 双冲突同时保留两项失败原因
        res_11 = check_fixed_base_external_and_arm_self(
            base_pose_w=base_pose, q_traj_or_single_rad=q_self_ce, finger_gap_m=0.08,
            static_fixture_shapes=static_hit,
        )
        self.assertEqual(
            res_11['combined_veto']['veto_sources'],
            ['base_external_static_collision', 'arm_self_collision'],
        )

        # 5) INPUT_INVALID 优先级最高
        merged_inv = merge_verifier_with_base_static_check(
            {'overall_status': 'INPUT_INVALID', 'allow_offline_pregrasp_pass': False, 'issue_categories': ['INPUT_INVALID']},
            res_11,
        )
        self.assertEqual(merged_inv['merged_status'], 'INPUT_INVALID')
        self.assertFalse(merged_inv['merged_allow_offline_pregrasp_pass'])

        # 6) 空静态结构显式声明不覆盖未知空间 / S5 / S6b
        res_empty = check_fixed_base_external_static_only(base_pose_w=base_pose, static_fixture_shapes=[])
        self.assertEqual(res_empty['static_check_scope'], 'no_static_fixtures_provided')
        self.assertFalse(res_empty['covers_unknown_space'])
        self.assertFalse(res_empty['covers_esdf_only_obstacles'])
        self.assertFalse(res_empty['covers_unmodeled_obstacles'])
        self.assertTrue(any('S5' in x for x in res_empty['unresolved_known_limits']))
        self.assertTrue(any('S6b' in x for x in res_empty['unresolved_known_limits']))


class TestR36ContactAuditAndStrictEpisodeEval(unittest.TestCase):
    def test_contact_audit_activation_status_distinction(self) -> None:
        rec = StrictActivatedContactRecorder(
            target_prim_prefix='/World/Scene/Obj_target',
            inactive_parked_prefixes={'/World/Scene/Obj_parked'},
            active_neighbor_prefixes={'/World/Scene/Obj_neighbor'},
        )
        self.assertEqual(
            rec.classify_pair('/World/Ground/Plane', '/World/Scene/Obj_parked/col', phase='extract', policy=None),
            'expected_inactive_parked_ground_rest',
        )
        self.assertEqual(
            rec.classify_pair('/World/Ground/Plane', '/World/Scene/Obj_neighbor/col', phase='extract', policy=None),
            'unexpected_active_neighbor_ground_drop',
        )
        self.assertEqual(
            rec.classify_pair('/World/Ground/Plane', '/World/Scene/Obj_target/col', phase='extract', policy=None),
            'unexpected_held_target_ground_drop',
        )
        self.assertEqual(
            rec.classify_pair('/World/Ground/Plane', '/World/Scene/Shelf/Leg', phase='extract', policy=None),
            'expected_fixture_ground_support',
        )
        # 未知激活态物体触地绝不默认归类为安全停放！
        self.assertEqual(
            rec.classify_pair('/World/Ground/Plane', '/World/Scene/Obj_mystery/col', phase='extract', policy=None),
            'unknown_activation_scene_ground_contact',
        )

    def test_strict_episode_posthoc_rejects_all_six_exp21e_counterexamples_and_neighbor_disturbance(self) -> None:
        dt = 1.0 / 120.0
        proc_id = 'proc_run_01'
        src_id = 'cap_run_01'

        def _make_good():
            exec_res = {
                'completed_all_stages': True,
                'locked_contact_entity': '/World/Scene/Obj_mug',
                'contact_entity_switched': False,
                'predicted_target_contact_link_status': 'LINKED_CONFIRMED',
                'processing_run_id': proc_id,
                'source_capture_run_id': src_id,
                'stage_records': [
                    {'stage_id': '5_shelf_extract', 'start_step': 0, 'end_step': 10, 'n_steps': 10},
                    {'stage_id': '7_hold_2s', 'start_step': 10, 'end_step': 250, 'n_steps': 240},
                ],
            }
            rows = []
            # 10 extract steps + 240 hold steps
            for i in range(1, 11):
                rows.append({
                    'stage': '5_shelf_extract',
                    'sim_step': i,
                    'sim_time_s': i * dt,
                    'target_max_x_m': 0.85,
                    'target_lift_dz_m': 0.05,
                    'contact_entity': '/World/Scene/Obj_mug',
                    'processing_run_id': proc_id,
                    'source_capture_run_id': src_id,
                    'neighbors': {'can_1': {'pos_w': [1.0, 0.2, 0.55], 'quat_wxyz': [1.0, 0.0, 0.0, 0.0]}},
                })
            for i in range(11, 251):
                rows.append({
                    'stage': '7_hold_2s',
                    'sim_step': i,
                    'sim_time_s': i * dt,
                    'target_max_x_m': 0.84,
                    'target_lift_dz_m': 0.12,
                    'contact_entity': '/World/Scene/Obj_mug',
                    'processing_run_id': proc_id,
                    'source_capture_run_id': src_id,
                    'neighbors': {'can_1': {'pos_w': [1.0, 0.2, 0.55], 'quat_wxyz': [1.0, 0.0, 0.0, 0.0]}},
                })
            return exec_res, rows

        # 完整正例 -> 四项全 True
        ex, rows = _make_good()
        r_ok = evaluate_strict_episode_posthoc(
            exec_result=ex, posthoc_target_trajectory=rows,
            expected_processing_run_id=proc_id, expected_source_capture_run_id=src_id,
            category_evidence_verified=True,
        )
        self.assertTrue(r_ok['category_grasp_success'], r_ok)
        self.assertEqual(r_ok['continuous_hold_ticks'], 240)
        self.assertAlmostEqual(r_ok['hold_min_clearance_mm'], 60.0, places=1)
        self.assertAlmostEqual(r_ok['hold_min_lift_dz_mm'], 120.0, places=1)

        # 反例 1: 缺失全部步号
        ex1, rows1 = _make_good()
        for r in rows1:
            r.pop('sim_step')
        r1 = evaluate_strict_episode_posthoc(exec_result=ex1, posthoc_target_trajectory=rows1, expected_processing_run_id=proc_id, expected_source_capture_run_id=src_id, category_evidence_verified=True)
        self.assertFalse(r1['mechanical_hold_ok'])
        self.assertFalse(r1['category_grasp_success'])

        # 反例 2: 缺失 processing_run_id
        ex2, rows2 = _make_good()
        ex2.pop('processing_run_id')
        for r in rows2:
            r.pop('processing_run_id')
        r2 = evaluate_strict_episode_posthoc(exec_result=ex2, posthoc_target_trajectory=rows2, category_evidence_verified=True)
        self.assertFalse(r2['mechanical_hold_ok'])
        self.assertFalse(r2['category_grasp_success'])

        # 反例 3: 缺失 source_capture_run_id
        ex3, rows3 = _make_good()
        ex3.pop('source_capture_run_id')
        for r in rows3:
            r.pop('source_capture_run_id')
        r3 = evaluate_strict_episode_posthoc(exec_result=ex3, posthoc_target_trajectory=rows3, category_evidence_verified=True)
        self.assertFalse(r3['mechanical_hold_ok'])
        self.assertFalse(r3['category_grasp_success'])

        # 反例 4: 缺失逐拍接触实体
        ex4, rows4 = _make_good()
        for r in rows4:
            r.pop('contact_entity')
        r4 = evaluate_strict_episode_posthoc(exec_result=ex4, posthoc_target_trajectory=rows4, expected_processing_run_id=proc_id, expected_source_capture_run_id=src_id, category_evidence_verified=True)
        self.assertFalse(r4['mechanical_hold_ok'])
        self.assertFalse(r4['category_grasp_success'])

        # 反例 5: 目标身份 UNKNOWN
        ex5, rows5 = _make_good()
        ex5['predicted_target_contact_link_status'] = 'UNKNOWN'
        r5 = evaluate_strict_episode_posthoc(exec_result=ex5, posthoc_target_trajectory=rows5, expected_processing_run_id=proc_id, expected_source_capture_run_id=src_id, category_evidence_verified=True)
        self.assertTrue(r5['mechanical_hold_ok'])
        self.assertFalse(r5['target_identity_linked'])
        self.assertFalse(r5['category_grasp_success'])

        # 反例 6: 抽出发生在保持之后
        ex6, rows6 = _make_good()
        reordered = rows6[10:] + rows6[:10]
        r6 = evaluate_strict_episode_posthoc(exec_result=ex6, posthoc_target_trajectory=reordered, expected_processing_run_id=proc_id, expected_source_capture_run_id=src_id, category_evidence_verified=True)
        self.assertFalse(r6['stage_order_valid'])
        self.assertFalse(r6['mechanical_hold_ok'])
        self.assertFalse(r6['category_grasp_success'])

        # 邻物显著旋转/位移扰动被检出
        ex7, rows7 = _make_good()
        ang = math.radians(30.0)
        rows7[100]['neighbors'] = {'can_1': {'pos_w': [1.0, 0.26, 0.55], 'quat_wxyz': [math.cos(ang / 2), 0.0, 0.0, math.sin(ang / 2)]}}
        r7 = evaluate_strict_episode_posthoc(exec_result=ex7, posthoc_target_trajectory=rows7, expected_processing_run_id=proc_id, expected_source_capture_run_id=src_id, category_evidence_verified=True)
        self.assertFalse(r7['mechanical_hold_ok'])
        self.assertGreater(r7['neighbor_max_displacement_m'], 0.05)
        self.assertGreater(r7['neighbor_max_rotation_deg'], 25.0)


class TestR37PerceptionIsolationAndComfortViewpoints(unittest.TestCase):
    def test_online_segmenter_context_isolation_and_valid_depth_intersection(self) -> None:
        fake_online_seg = SimpleNamespace(backend_name='yoloe_text_seg')
        oracle_seg = OracleSegmenter()
        vd = np.ones((8, 8), dtype=bool)
        fake_frame = SimpleNamespace(instance_id_mask=np.zeros((8, 8), dtype=np.int32))

        ctx_online = build_segmenter_context(
            fake_online_seg,
            valid_depth=vd,
            match_mode='broad',
            oracle_frame=fake_frame,
            target_prim_prefix='/World/Scene/Obj_mug',
        )
        self.assertNotIn('frame', ctx_online)
        self.assertNotIn('target_prim_prefix', ctx_online)
        self.assertIn('valid_depth', ctx_online)

        ctx_oracle = build_segmenter_context(
            oracle_seg,
            valid_depth=vd,
            oracle_frame=fake_frame,
            target_prim_prefix='/World/Scene/Obj_mug',
        )
        self.assertEqual(ctx_oracle['context_mode'], 'controlled_oracle_only')
        self.assertIn('frame', ctx_oracle)

        # 真实在线网络收到仿真/真值键时直接报错拒绝
        with self.assertRaises(ValueError):
            validate_online_segmenter_context({'frame': fake_frame, 'valid_depth': vd})
        with self.assertRaises(ValueError):
            validate_online_segmenter_context({'target_prim_prefix': '/World/Scene/Obj_mug'})

        # valid_depth 与深度有限范围求交，且目标失败时保留障碍物掩膜
        t_m = np.zeros((20, 20), dtype=bool)
        t_m[2:12, 2:12] = True  # 100 px
        o_m = np.zeros((20, 20), dtype=bool)
        o_m[12:18, 12:18] = True
        dets = [
            InstanceDetection(0, 0, 'mug', 0.9, (2, 2, 12, 12), t_m, int(t_m.sum())),
            InstanceDetection(1, 1, 'bottle', 0.85, (12, 12, 18, 18), o_m, int(o_m.sum())),
        ]
        depth = np.full((20, 20), 0.7, dtype=np.float32)
        vd_mask = np.ones((20, 20), dtype=bool)
        vd_mask[t_m] = False  # 目标处深度无效，障碍处有效
        res = resolve_target_and_obstacle_masks(
            image_hw=(20, 20), target_class='mug', detections=dets,
            strict_allowed_names=('mug',), broad_allowed_names=('mug', 'cup'),
            match_mode='strict', min_target_pixels=50, depth_m=depth, valid_depth=vd_mask,
        )
        self.assertEqual(res['match_status'], 'no_valid_depth')
        self.assertFalse(res['target_found'])
        # 失败时不仅保留原有非目标障碍，也将未验证目标区域并入 obstacle_mask 防碰撞
        self.assertEqual(int((res['obstacle_mask'] & o_m).sum()), int(o_m.sum()))
        self.assertEqual(int(res['obstacle_mask'].sum()), int((o_m | t_m).sum()))

    def test_comfort_viewpoint_profile_within_unchanged_comfort_limits(self) -> None:
        # 经典表保持历史原值不变（J4=±1.15）且公共舒适限位不变
        self.assertAlmostEqual(SHELF_VIEWPOINTS_Q_RAD['SV_left_oblique'][3], -1.15, places=4)
        self.assertAlmostEqual(SHELF_VIEWPOINTS_Q_RAD['SV_right_oblique'][3], 1.15, places=4)
        self.assertEqual(tuple(XARM6_COMFORT_LIMITS_DEG[3]), (-60.0, 60.0))

        # 新 comfort 档位（含过渡位姿）全部 6 关节严格位于 XARM6_COMFORT_LIMITS_DEG 内且未简单裁剪 J4
        lim = get_joint_limits_rad('comfort')
        comfort_vps = get_shelf_viewpoints('comfort')
        self.assertEqual(set(comfort_vps.keys()), set(SHELF_VIEWPOINTS_Q_RAD.keys()))
        for name, q in (*comfort_vps.items(), ('comfort_via', SHELF_COMFORT_VIA_Q_RAD)):
            q_arr = np.asarray(q, dtype=np.float64)
            self.assertTrue(np.all(q_arr >= lim[:, 0]) and np.all(q_arr <= lim[:, 1]), msg=f'{name} outside comfort limits')
        # 确认并非仅裁剪 J4（其余关节亦经 IK 同步重解）
        self.assertNotAlmostEqual(
            SHELF_VIEWPOINTS_COMFORT_Q_RAD['SV_left_oblique'][2],
            SHELF_VIEWPOINTS_Q_RAD['SV_left_oblique'][2],
            places=2,
        )


class TestR38ProvenanceBinding(unittest.TestCase):
    def test_all_eight_binding_cases_and_normal_failure_not_corrupted(self) -> None:
        cfg = UnifiedShelfSceneCfg(shelf_clearance_m=0.35, include_side_walls=True, include_back_wall=True)
        static_shapes = build_static_fixture_shapes(cfg)
        bp = [0.32, 0.0, 0.0]
        q_start = [-0.0698, -1.6406, -0.0454, -0.0087, 1.6965, -0.0401]
        cands = [
            {'candidate_id': f'c{i}', 'allowed_flips': [False, True], 'pregrasp_opening_m': 0.080, 'closing_opening_m': 0.056}
            for i in range(4)
        ]
        manifest = build_episode_provenance_manifest(
            source_capture_run_id='cap_20261225',
            processing_run_id='proc_20261225',
            scene_id='C06_shelf_mug_handle_side',
            static_fixture_shapes=static_shapes,
            obs_frame_order=['O', 'F1'],
            obs_frame_digests={'O': 'sha_o', 'F1': 'sha_f1'},
            map_id='b2_map_v1',
            target_points_sha256='sha_tpc',
            base_pose_w=bp,
            q_start_rad=q_start,
            candidates=cands,
            method_config={'segmentation': 'yoloe_text_seg', 'mapping': 'nvblox_torch_mapper'},
        )

        def _make_plans():
            return [
                {
                    'candidate_id': 'c0', 'source_capture_run_id': 'cap_20261225', 'processing_run_id': 'proc_20261225',
                    'map_id': 'b2_map_v1', 'obs_frame_order': ['O', 'F1'], 'base_pose_w': bp, 'q_start_rad': q_start,
                    'pregrasp_opening_m': 0.080, 'closing_opening_m': 0.056,
                    'plan_valid': True, 'plan_status': 'succeeded', 'selected_flip_180': False, 'trajectory_id': 'traj_c0',
                },
                # 正常失败候选 c1, c2, c3
                *[
                    {
                        'candidate_id': f'c{i}', 'source_capture_run_id': 'cap_20261225', 'processing_run_id': 'proc_20261225',
                        'map_id': 'b2_map_v1', 'obs_frame_order': ['O', 'F1'], 'base_pose_w': bp, 'q_start_rad': q_start,
                        'pregrasp_opening_m': 0.080, 'closing_opening_m': 0.056,
                        'plan_valid': False, 'plan_status': 'pregrasp_failed', 'failure_reason': 'curobo_pregrasp_failed',
                    }
                    for i in (1, 2, 3)
                ],
            ]

        # 8) 完整候选含正常失败 -> 绑定通过、绝不误判为数据损坏！
        ok_res = validate_episode_stage_binding(
            manifest=manifest, static_fixture_shapes=static_shapes, plan_results=_make_plans(),
            actual_obs_frame_order=['O', 'F1'], actual_map_id='b2_map_v1', actual_q_start_rad=q_start,
        )
        self.assertTrue(ok_res['binding_valid'], ok_res)
        self.assertFalse(ok_res['data_corrupted'])
        self.assertEqual(ok_res['n_valid_plans'], 1)
        self.assertEqual(ok_res['n_normal_plan_failures'], 3)

        # 1) 同一候选结果重复 4 次
        plans_dup4 = [_make_plans()[0]] * 4
        r_dup4 = validate_episode_stage_binding(manifest=manifest, static_fixture_shapes=static_shapes, plan_results=plans_dup4)
        self.assertFalse(r_dup4['binding_valid'])

        # 2) 少一条规划结果
        r_miss1 = validate_episode_stage_binding(manifest=manifest, static_fixture_shapes=static_shapes, plan_results=_make_plans()[:3])
        self.assertFalse(r_miss1['binding_valid'])

        # 3) 多一条规划结果
        extra = dict(_make_plans()[0], candidate_id='c99')
        r_extra1 = validate_episode_stage_binding(manifest=manifest, static_fixture_shapes=static_shapes, plan_results=[*_make_plans(), extra])
        self.assertFalse(r_extra1['binding_valid'])

        # 4) 静态场景被清空
        r_empty_st = validate_episode_stage_binding(manifest=manifest, static_fixture_shapes=[], plan_results=_make_plans())
        self.assertFalse(r_empty_st['binding_valid'])

        # 5) 规划结果来自其他站位
        plans_other_bp = _make_plans()
        plans_other_bp[0]['base_pose_w'] = [0.40, 0.15, 0.0]
        r_other_bp = validate_episode_stage_binding(manifest=manifest, static_fixture_shapes=static_shapes, plan_results=plans_other_bp)
        self.assertFalse(r_other_bp['binding_valid'])

        # 6) 地图或帧顺序变化
        r_map = validate_episode_stage_binding(
            manifest=manifest, static_fixture_shapes=static_shapes, plan_results=_make_plans(),
            actual_map_id='b2_map_v2_tampered',
        )
        self.assertFalse(r_map['binding_valid'])
        r_order = validate_episode_stage_binding(
            manifest=manifest, static_fixture_shapes=static_shapes, plan_results=_make_plans(),
            actual_obs_frame_order=['F1', 'O'],
        )
        self.assertFalse(r_order['binding_valid'])

        # 7) 起始状态变化
        r_qstart = validate_episode_stage_binding(
            manifest=manifest, static_fixture_shapes=static_shapes, plan_results=_make_plans(),
            actual_q_start_rad=[v + 0.15 for v in q_start],
        )
        self.assertFalse(r_qstart['binding_valid'])


if __name__ == '__main__':
    unittest.main()
