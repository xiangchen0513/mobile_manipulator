"""exp13 任务 13D 纯离线接触审计单元测试（零 Isaac Sim 依赖）。

覆盖：
- 正常轮地支撑、抬升前目标底面支撑、闭合至保持预期双指夹持；
- 进近夹指早碰、掌部/D435支架碰目标、机械臂碰活动邻物、抽出持物拖底（验证 contact_safety=NORMAL != 严格零意外接触）；
- 同一步起止瞬态接触（仅在 recent_events、不在 active_pairs）；
- 多步持续接触与环形缓冲重复序号去重；
- 缺失 category/policy 字段、20 Hz 跳步、事件序号断层溢出、未知类别（强制 unknown，禁止判 pass）；
- 非零受力/冲量与接触报告严格分离及逐物理步明细可独立复算性。
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from launch.experiments.exp13_refactor_regression.run_13d_offline_contact_audit import (
    _audit_three_historical_13d_runs,
    _run_synthetic_contact_scenarios,
)


class Test13DOfflineContactAudit(unittest.TestCase):
    def test_synthetic_ten_contact_scenarios_and_step_recomputation(self) -> None:
        res = _run_synthetic_contact_scenarios()
        self.assertEqual(res['n_scenarios'], 10)
        self.assertTrue(res['all_scenarios_passed'])
        self.assertTrue(res['all_summaries_recomputable_from_step_details'])

        by_id = {row['case_id']: row for row in res['scenario_summary_table']}
        self.assertEqual(by_id['S01_clean_nominal_support_and_clamp']['strict_verdict'], 'pass')
        self.assertEqual(by_id['S01_clean_nominal_support_and_clamp']['force_status'], 'not_recorded')

        # contact_safety=NORMAL MUST NOT hide early finger, palm, neighbor, or floor-drag collisions!
        for fail_id in (
            'S02_approach_early_finger_target_hit',
            'S03_palm_hits_target_normal_safety',
            'S04_arm_hits_neighbor_normal_safety',
            'S05_held_target_floor_drag_in_extract',
            'S06_same_step_transient_found_and_lost',
        ):
            with self.subTest(case_id=fail_id):
                self.assertTrue(by_id[fail_id]['cs_all_normal'])
                self.assertEqual(by_id[fail_id]['strict_verdict'], 'fail')

        # Transient vs sustained separation
        self.assertEqual(by_id['S06_same_step_transient_found_and_lost']['unexp_sustained'], {})
        self.assertEqual(
            by_id['S06_same_step_transient_found_and_lost']['unexp_transient'],
            {'unexpected_robot_neighbor': 1},
        )
        self.assertEqual(by_id['S07_sustained_multistep_and_duplicate_dedup']['strict_verdict'], 'pass')
        self.assertEqual(by_id['S07_sustained_multistep_and_duplicate_dedup']['dup_dropped'], 4)

        # Missing fields / step gaps / sequence overflow -> unknown (NEVER pass!)
        self.assertEqual(by_id['S08_missing_fields_cannot_pass']['strict_verdict'], 'unknown')
        self.assertFalse(by_id['S08_missing_fields_cannot_pass']['audit_complete'])
        self.assertEqual(by_id['S09_subsampled_step_gap_and_sequence_overflow']['strict_verdict'], 'unknown')
        self.assertFalse(by_id['S09_subsampled_step_gap_and_sequence_overflow']['audit_complete'])

        # Force telemetry separation
        s10 = by_id['S10_force_separation_fixture_stop_and_unknown_pair']
        self.assertEqual(s10['force_status'], 'recorded_all_steps')
        self.assertEqual(s10['nonzero_force_n'], 2)
        self.assertEqual(s10['unexp_force_n'], 1)
        self.assertFalse(s10['cs_all_normal'])
        self.assertEqual(s10['strict_verdict'], 'fail')

    def test_historical_three_13d_runs_evidence_boundary(self) -> None:
        hist = _audit_three_historical_13d_runs()
        self.assertEqual(len(hist['attempts']), 3)
        by_att = {a['attempt']: a for a in hist['attempts']}
        self.assertFalse(by_att['v1']['entered_physical_grasp'])
        self.assertFalse(by_att['v2']['entered_physical_grasp'])
        self.assertIn('AttributeError', str(by_att['v2']['stop_reason_evidence']['report_json_fatal_error']))
        self.assertTrue(by_att['v3']['entered_physical_grasp'])
        self.assertTrue(by_att['v3']['retained_positive_evidence']['L7_hold_stable_2s'])
        self.assertEqual(by_att['v3']['retracted_or_unknown_claims']['corrected_strict_zero_unexpected_contact'], 'unknown')
        self.assertEqual(by_att['v3']['retracted_or_unknown_claims']['corrected_force_telemetry_status'], 'not_recorded')

    def test_codex_1745_contact_sequence_gaps_bad_containers_and_impulse_only_fail(self) -> None:
        """Codex 17:45 反例：中间漏号 [1,3]、末号缺项 top=2 仅见 1、错误容器类型均标 unknown；仅掌部非零冲量须判 fail；旧事件复现不误报。"""
        from launch.experiments.exp13_refactor_regression import run_13d_offline_contact_audit as a
        from mobile_manipulator.evaluation.contact_audit import StrictPhaseContactRecorder

        resolver, policy = a._build_real_policy()
        finger = (a.FINGER_L, a.TARGET_BOX_COLLIDER)
        palm = (a.PALM_LINK6, a.TARGET_BOX_COLLIDER)

        # 1) Middle gap: [1, 3] with top=3 missing seq 2 -> audit_complete=False, strict='unknown'
        rec_mid = StrictPhaseContactRecorder(target_prim_prefix='/World/Scene/Obj_box')
        snap_mid = a._make_snapshot(
            resolver, policy, active_raw_pairs=[finger],
            recent_raw_events=[dict(pair=finger, sequence=1), dict(pair=finger, sequence=3)],
            event_sequence=3,
        )
        rec_mid.record_step(sim_step=1, phase='close', snapshot=snap_mid, contact_safety_state='NORMAL')
        s_mid = rec_mid.summary()
        self.assertFalse(s_mid['audit_complete'])
        self.assertEqual(s_mid['strict_zero_unexpected_contact'], 'unknown')
        self.assertTrue(any('missing [2]' in g['detail'] for g in s_mid['audit_gaps']))

        # 2) End gap: [1] with top=2 missing seq 2 -> audit_complete=False, strict='unknown'
        rec_end = StrictPhaseContactRecorder(target_prim_prefix='/World/Scene/Obj_box')
        snap_end = a._make_snapshot(
            resolver, policy, active_raw_pairs=[finger],
            recent_raw_events=[dict(pair=finger, sequence=1)],
            event_sequence=2,
        )
        rec_end.record_step(sim_step=1, phase='close', snapshot=snap_end, contact_safety_state='NORMAL')
        s_end = rec_end.summary()
        self.assertFalse(s_end['audit_complete'])
        self.assertEqual(s_end['strict_zero_unexpected_contact'], 'unknown')

        # 3) Bad container types (active_pairs dict / recent_events dict / event_sequence str) -> unknown!
        for field, bad_val in (('active_pairs', {'invalid': 1}), ('recent_events', {'invalid': 1}), ('event_sequence', '3')):
            with self.subTest(bad_field=field):
                rec_bad = StrictPhaseContactRecorder(target_prim_prefix='/World/Scene/Obj_box')
                snap_bad = a._make_snapshot(resolver, policy, active_raw_pairs=[], recent_raw_events=[], event_sequence=0)
                snap_bad[field] = bad_val
                rec_bad.record_step(sim_step=1, phase='close', snapshot=snap_bad, contact_safety_state='NORMAL')
                sb = rec_bad.summary()
                self.assertFalse(sb['audit_complete'])
                self.assertEqual(sb['strict_zero_unexpected_contact'], 'unknown')

        # 4) Unexpected palm impulse ONLY (0.15 N*s, active_pairs=[]) -> strict='fail', event/force/safety still separated!
        rec_imp = StrictPhaseContactRecorder(target_prim_prefix='/World/Scene/Obj_box')
        snap_empty = a._make_snapshot(resolver, policy, active_raw_pairs=[], recent_raw_events=[], event_sequence=0)
        rec_imp.record_step(
            sim_step=1, phase='close', snapshot=snap_empty, contact_safety_state='NORMAL',
            step_impulses=[{'pair': palm, 'impulse_norm_ns': 0.15}],
        )
        s_imp = rec_imp.summary()
        self.assertTrue(s_imp['audit_complete'])
        self.assertTrue(s_imp['contact_safety_normal_all_steps'])
        self.assertFalse(s_imp['any_unexpected_contact_event_detected'])
        self.assertTrue(s_imp['any_unexpected_force_detected'])
        self.assertEqual(s_imp['unexpected_nonzero_force_count'], 1)
        self.assertEqual(s_imp['strict_zero_unexpected_contact'], 'fail')

        # 5) Re-appearing old ring-buffer events across consecutive steps MUST NOT trigger false missing-sequence gap!
        rec_ring = StrictPhaseContactRecorder(target_prim_prefix='/World/Scene/Obj_box', initial_event_sequence=10)
        snap_s1 = a._make_snapshot(
            resolver, policy, active_raw_pairs=[finger],
            recent_raw_events=[dict(pair=finger, sequence=10), dict(pair=finger, sequence=11)],
            event_sequence=11,
        )
        snap_s2 = a._make_snapshot(
            resolver, policy, active_raw_pairs=[finger],
            recent_raw_events=[dict(pair=finger, sequence=10), dict(pair=finger, sequence=11), dict(pair=finger, sequence=12)],
            event_sequence=12,
        )
        snap_s3 = a._make_snapshot(
            resolver, policy, active_raw_pairs=[finger],
            recent_raw_events=[dict(pair=finger, sequence=10), dict(pair=finger, sequence=11), dict(pair=finger, sequence=12)],
            event_sequence=12,
        )
        rec_ring.record_step(sim_step=101, phase='close', snapshot=snap_s1, contact_safety_state='NORMAL')
        rec_ring.record_step(sim_step=102, phase='close', snapshot=snap_s2, contact_safety_state='NORMAL')
        rec_ring.record_step(sim_step=103, phase='close', snapshot=snap_s3, contact_safety_state='NORMAL')
        s_ring = rec_ring.summary()
        self.assertTrue(s_ring['audit_complete'])
        self.assertEqual(s_ring['strict_zero_unexpected_contact'], 'pass')
        self.assertEqual(s_ring['audit_gap_count'], 0)

    def test_c06_four_base_auto_table_and_offline_continuous_recorder_against_real_executor(self) -> None:
        """离线验证：1) C06 四站位表自动从原始 JSON 生成且 v1 y=+0.140069 m；2) 只读记录器接入真实未修改 execute_grasp_6dof 全阶段无 unknown。"""
        import tempfile
        from types import SimpleNamespace
        import numpy as np

        from launch.experiments.exp13_refactor_regression import run_13d_offline_contact_audit as a
        from launch.experiments.exp13_refactor_regression.run_13d_continuous_grasp_check import (
            ContinuousExecutionReadOnlyRecorder,
            build_c06_four_base_correction_table,
        )
        from mobile_manipulator.grasping.generators import create_grasp_generator
        from mobile_manipulator.grasping.interface import GripperFrameAdapter, evaluate_proposals_four_stages
        from mobile_manipulator.perception.online_replay import build_fusion_and_obs_from_replay, load_online_observation_case
        from mobile_manipulator.scene.scene_cfg import get_scene_cfg
        from mobile_manipulator.tasks.grasp_executor_6dof import GraspPlanner6D, execute_grasp_6dof

        # 1) C06 four-base correction table auto-generated directly from original JSON
        c06_tbl = build_c06_four_base_correction_table()
        self.assertEqual(c06_tbl['total_matrix_combinations'], 12)
        self.assertEqual(c06_tbl['eligible_for_physical_submission_count'], 0)
        rows = c06_tbl['four_base_rows']
        self.assertAlmostEqual(rows[1]['base_y_m'], 0.140069, places=5)
        self.assertAlmostEqual(rows[2]['base_yaw_deg'], -16.109, places=1)
        self.assertAlmostEqual(rows[3]['base_x_m'], 0.329768, places=5)
        self.assertAlmostEqual(rows[3]['base_y_m'], -0.120055, places=5)

        # 2) Build a real C02 online plan on CPU and run REAL unmodified execute_grasp_6dof on a FakeContinuousRuntime!
        case = load_online_observation_case(ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1/C02_shelf_simple_box', max_views=2)
        built = build_fusion_and_obs_from_replay(case)
        planner = GraspPlanner6D(table_height_m=case.floor_z_m)
        props = create_grasp_generator('offcenter_analytical').generate(built['obs'])
        ev = evaluate_proposals_four_stages(
            props, built['obs'], adapter=GripperFrameAdapter(), planner=planner,
            validator=built['online_validator'], q_plan_start=case.q_start_canon,
            k_plan_budget=16, rm4d=None, rm4d_min_threshold=None,
            use_method_raw_score_order=True, enable_online_gripper_target_check=True,
            require_held_object_check=True, check_closing_sweep=True,
        )
        self.assertTrue(ev.planned_feasible)
        pick = ev.planned_feasible[0]
        grasp, plan = pick.adapted.grasp, pick.plan

        resolver, policy = a._build_real_policy()
        box_spec = next(o for o in get_scene_cfg('exp04_rack35_mixed').objects if o.name == 'box')

        class _FakeTensor:
            def __init__(self, arr):
                self._arr = np.asarray(arr, dtype=np.float64)
            def __getitem__(self, item):
                return _FakeTensor(self._arr[item])
            def detach(self): return self
            def cpu(self): return self
            def numpy(self): return self._arr.copy()
            def __float__(self): return float(self._arr)

        class _FakeRuntime:
            def __init__(self):
                self.dt = 1.0 / 120.0
                self.steps = 35
                self._q = np.asarray(case.q_start_canon, dtype=np.float64).copy()
                self._g = 1.0
                self._ev_seq = 10
                self._cmd_seq = 0
                self._cmd_status = {}
                self._cmd_steps_left = {}
                self._active_cmd = None
                self.arm_command = SimpleNamespace(target=self._q.copy())
                self.gripper = SimpleNamespace(opening=1.0)
                self.base_command = [0.0, 0.0, 0.0]
                self.contact_safety = SimpleNamespace(state='NORMAL')
                self._box_state = np.array([[1.05, 0.0, 0.5475, 1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
                bx, by, byaw = case.base_pose_w
                self._robot_state = np.array([[bx, by, 0.0, np.cos(0.5 * byaw), 0.0, 0.0, np.sin(0.5 * byaw)]], dtype=np.float64)
                self.robot = SimpleNamespace(data=SimpleNamespace(root_state_w=_FakeTensor(self._robot_state)))
                self.scene = SimpleNamespace(
                    objects={'box': SimpleNamespace(data=SimpleNamespace(root_state_w=_FakeTensor(self._box_state)))},
                    specs={'box': box_spec},
                )
                self._recent = []
                self.collision_state = self._make_snap()

            def _make_snap(self):
                # Wheel on ground always; box on floor before micro_lift; finger clamp from close onward
                pairs = [(a.WHEEL_SUPPORT_COLLIDERS[0], a.GROUND_COLLIDER)]
                if self._g < 0.5:
                    pairs.append((a.FINGER_L, a.TARGET_BOX_COLLIDER))
                    pairs.append((a.FINGER_R, a.TARGET_BOX_COLLIDER))
                if self._box_state[0, 2] <= 0.555:
                    pairs.append((a.TARGET_BOX_COLLIDER, a.SHELF_FLOOR_COLLIDER))
                self._ev_seq += 1
                self._recent.append({'pair': pairs[0], 'sequence': self._ev_seq})
                self._recent = self._recent[-64:]
                return a._make_snapshot(resolver, policy, active_raw_pairs=pairs, recent_raw_events=self._recent, event_sequence=self._ev_seq)

            def actual_arm_q(self): return self._q.copy()
            def actual_gripper_opening(self): return self._g
            def safety_ticket(self): return (1, 0)
            def submit_gripper_target(self, opening):
                self.gripper.opening = float(opening)
            def submit_arm_target(self, q_tgt, **kwargs):
                self._cmd_seq += 1
                self.arm_command.target = np.asarray(q_tgt, dtype=np.float64).copy()
                self._cmd_status[self._cmd_seq] = 'running'
                self._cmd_steps_left[self._cmd_seq] = 2
                self._active_cmd = self._cmd_seq
                return self._cmd_seq
            def command_result(self, cid):
                return {'status': self._cmd_status.get(cid, 'succeeded')}
            def stop_base(self):
                self.base_command = [0.0, 0.0, 0.0]
            def reset(self):
                pass
            def step(self, render=False):
                self.steps += 1
                # Move gripper smoothly toward target (clamps at 0.45 on box when closing to 0.0)
                if self.gripper.opening < 0.05:
                    self._g = 0.45
                else:
                    self._g = self.gripper.opening
                if self._active_cmd is not None and self._cmd_steps_left[self._active_cmd] > 0:
                    self._cmd_steps_left[self._active_cmd] -= 1
                    if self._cmd_steps_left[self._active_cmd] == 0:
                        self._q = self.arm_command.target.copy()
                        self._cmd_status[self._active_cmd] = 'succeeded'
                        # Simulate box lifting/extracting once clamped
                        if self._g < 0.5:
                            tcp_w, _ = planner.ik.tcp_world_pose(case.base_pose_w, self._q, grasp.tcp_offset_z_m)
                            self._box_state[0, :3] = tcp_w
                            self.scene.objects['box'].data.root_state_w = _FakeTensor(self._box_state)
                self.collision_state = self._make_snap()
                return {'step': self.steps}

        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / 'steps.jsonl'
            rec = ContinuousExecutionReadOnlyRecorder(
                rt,
                target_object_name='box',
                target_prim_prefix='/World/Scene/Obj_box',
                target_eval_spec=box_spec,
                shelf_front_edge_x=case.shelf_front_edge_x,
                support_colliders=a.WHEEL_SUPPORT_COLLIDERS,
                initial_event_sequence=rt._ev_seq,
                base_pose_reader=lambda _rt: case.base_pose_w,
                target_state_reader=lambda _rt: (_rt._box_state[0, :3].copy(), _rt._box_state[0, 3:7].copy()),
                jsonl_path=jpath,
            )
            rec.attach()
            try:
                # 1) Simulate observe steps
                rec.begin_observation('SV_front_mid')
                for _ in range(3):
                    rt.step()
                # 2) Execute REAL unmodified execute_grasp_6dof!
                rec.begin_grasp_execution(plan, pre_open_cmd=grasp.pregrasp_gripper_command())
                rep = execute_grasp_6dof(
                    rt, planner, built['online_validator'], grasp,
                    trial_name='offline_fake_continuous', object_name='box',
                    angle_label='top1', base_pose=case.base_pose_w,
                    render=False, online_planning_mode=True,
                    planning_scene_poses={}, precomputed_plan=plan,
                    hold_base_during_grasp=True,
                )
            finally:
                rec.detach()

            summ = rec.build_summary(target_z_init_m=0.5475)
            self.assertTrue(rep.executed)
            self.assertTrue(summ['no_reset_after_observe_verified'])
            self.assertTrue(summ['contiguous_every_physics_step'])
            self.assertEqual(summ['unknown_phase_step_count'], 0)
            for ph in ('observe', 'preopen', 'transit', 'pregrasp', 'approach', 'close', 'micro_lift', 'extract', 'post_lift', 'hold'):
                self.assertGreater(summ['step_counts_by_phase'].get(ph, 0), 0, msg=f'Missing phase {ph}: {summ["step_counts_by_phase"]}')
            self.assertEqual(summ['step_counts_by_phase']['hold'], 240)
            self.assertTrue(summ['strict_contact_audit']['audit_complete'])
            self.assertEqual(summ['strict_contact_audit']['strict_zero_unexpected_contact'], 'pass')
            self.assertEqual(summ['strict_contact_audit']['force_telemetry_status'], 'not_recorded')
            self.assertTrue(jpath.is_file() and len(jpath.read_text(encoding='utf-8').splitlines()) == summ['total_physics_steps_recorded'])

            # 3) Verify unmatched arm waypoint is honestly labeled 'unknown' (NEVER guessed!) and reset() is caught!
            rt2 = _FakeRuntime()
            rec2 = ContinuousExecutionReadOnlyRecorder(
                rt2,
                target_object_name='box',
                target_prim_prefix='/World/Scene/Obj_box',
                target_eval_spec=box_spec,
                shelf_front_edge_x=case.shelf_front_edge_x,
                support_colliders=a.WHEEL_SUPPORT_COLLIDERS,
                initial_event_sequence=rt2._ev_seq,
                base_pose_reader=lambda _rt: case.base_pose_w,
                target_state_reader=lambda _rt: (_rt._box_state[0, :3].copy(), _rt._box_state[0, 3:7].copy()),
            )
            rec2.attach()
            try:
                rec2.begin_grasp_execution(plan, pre_open_cmd=grasp.pregrasp_gripper_command())
                rt2.reset()
                rt2.submit_arm_target([0.123, -0.456, 0.0, 0.0, 0.0, 0.0])  # bogus unmatched waypoint!
                rt2.step()
            finally:
                rec2.detach()
            s2 = rec2.build_summary(target_z_init_m=0.5475)
            self.assertFalse(s2['no_reset_after_observe_verified'])
            self.assertEqual(s2['unknown_phase_step_count'], 1)
            self.assertFalse(s2['strict_contact_audit']['audit_complete'])
            self.assertEqual(s2['strict_contact_audit']['strict_zero_unexpected_contact'], 'unknown')

    def test_parked_non_target_ground_rest_vs_target_ground_drop(self) -> None:
        """实测发现的回归：未激活停放物体落地面计为预期停放，目标物体落地面必须判意外跌落 fail。"""
        from launch.experiments.exp13_refactor_regression import run_13d_offline_contact_audit as a
        from mobile_manipulator.evaluation.contact_audit import StrictPhaseContactRecorder

        resolver, policy = a._build_real_policy()
        parked = (a.GROUND_COLLIDER, a.NEIGHBOR_CAN_COLLIDER)
        target_drop = (a.GROUND_COLLIDER, a.TARGET_BOX_COLLIDER)

        rec_ok = StrictPhaseContactRecorder(target_prim_prefix='/World/Scene/Obj_box', support_colliders=a.WHEEL_SUPPORT_COLLIDERS)
        snap_ok = a._make_snapshot(resolver, policy, active_raw_pairs=[parked], recent_raw_events=[], event_sequence=0)
        rec_ok.record_step(sim_step=1, phase='observe', snapshot=snap_ok, contact_safety_state='NORMAL')
        s_ok = rec_ok.summary()
        self.assertTrue(s_ok['audit_complete'])
        self.assertEqual(s_ok['strict_zero_unexpected_contact'], 'pass')
        self.assertEqual(s_ok['sustained_step_counts_by_category'], {'expected_non_target_scene_ground_rest': 1})

        rec_drop = StrictPhaseContactRecorder(target_prim_prefix='/World/Scene/Obj_box', support_colliders=a.WHEEL_SUPPORT_COLLIDERS)
        snap_drop = a._make_snapshot(resolver, policy, active_raw_pairs=[target_drop], recent_raw_events=[], event_sequence=0)
        rec_drop.record_step(sim_step=1, phase='extract', snapshot=snap_drop, contact_safety_state='NORMAL')
        s_drop = rec_drop.summary()
        self.assertTrue(s_drop['audit_complete'])
        self.assertEqual(s_drop['strict_zero_unexpected_contact'], 'fail')
        self.assertEqual(s_drop['unexpected_sustained_step_counts'], {'unexpected_held_target_ground_drop': 1})


if __name__ == '__main__':
    unittest.main()
