"""exp13 勘误与补强 · 任务 13D：纯离线接触审计器验证与历史 3 次冒烟证据边界复核（严禁启动 Isaac Sim）。

核心目标：
1. 只读审计 `20261222_1510_exp13_validation/13d_isaac_smoke{,_v2,_v3}` 三次尝试的覆盖范围、停止点与日志证据，
   保留 v3 公共执行器 `execute_grasp_6dof` 完成取出与保持的事实，同时将历史“零意外接触”结论修正为 `unknown`、
   受力遥测标记为 `not_recorded`，并显式披露 OracleSegmenter、理想底盘定位、采图后整场复位、无活动邻物与字段错读缺口；
2. 复用真实的 `EntityRoleResolver.for_scene(get_scene_cfg('exp04_rack35_mixed'))`、`ContactPolicy` 与
   `classify_contact`，按 `ContactObservation.snapshot()` 真实字段（`pair`/`category`/`policy`/`recent_events`/
   `event_sequence`，而非旧脚本误读的 `classification`）构造 10 组覆盖全部边界条件的合成物理步序列，
   离线验证 `StrictPhaseContactRecorder`，并输出可独立复算的逐物理步明细表与汇总表；
3. 给出下一阶段物理复验所需的逐物理步接触记录字段与停止条件，并将“从公共执行器 `execute_grasp_6dof`
   显式输出阶段切换信号”列为待决项（本轮禁止修改冻结公共执行器）。
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.evaluation.contact_audit import (
    VALID_EXECUTION_PHASES,
    StrictPhaseContactRecorder,
)
from mobile_manipulator.scene.contact_observation import classify_contact, table_part
from mobile_manipulator.scene.contact_policy import ContactPolicy, EntityRoleResolver
from mobile_manipulator.scene.scene_cfg import get_scene_cfg

SMOKE_BASE = ROOT / 'generated/experiments/exp13_refactor_regression/20261222_1510_exp13_validation'

WHEEL_SUPPORT_COLLIDERS = (
    '/World/Robot/base_footprint/collisions/mesh_1/cylinder',
    '/World/Robot/base_footprint/collisions/mesh_2/cylinder',
    '/World/Robot/base_footprint/collisions/mesh_3/cylinder',
    '/World/Robot/base_footprint/collisions/mesh_4/cylinder',
)
GROUND_COLLIDER = '/World/Ground/collisionPlane'
TARGET_BOX_COLLIDER = '/World/Scene/Obj_box/collisions'
NEIGHBOR_CAN_COLLIDER = '/World/Scene/Obj_can/collisions'
SHELF_FLOOR_COLLIDER = '/World/Scene/Shelf/Floor/collision'
SHELF_CEILING_COLLIDER = '/World/Scene/Shelf/Ceiling/collision'
FINGER_L = '/World/Robot/xarm_left_finger/collisions'
FINGER_R = '/World/Robot/xarm_right_finger/collisions'
PALM_LINK6 = '/World/Robot/xarm_link6/collisions'
ARM_LINK4 = '/World/Robot/xarm_link4/collisions'
ARM_LINK5 = '/World/Robot/xarm_link5/collisions'


def _build_real_policy() -> tuple[EntityRoleResolver, ContactPolicy]:
    cfg = get_scene_cfg('exp04_rack35_mixed')
    resolver = EntityRoleResolver.for_scene(cfg)
    policy = ContactPolicy(roles=resolver, support_colliders=WHEEL_SUPPORT_COLLIDERS)
    return resolver, policy


def _make_snapshot(
    resolver: EntityRoleResolver,
    policy: ContactPolicy,
    *,
    active_raw_pairs: list[tuple[str, str]],
    recent_raw_events: list[dict[str, Any]],
    event_sequence: int,
) -> dict[str, Any]:
    """按 ContactObservation.snapshot() 真实格式构造快照（仅使用真实 pair/category/policy/sequence 结构）。"""
    active_pairs = []
    for p0, p1 in active_raw_pairs:
        pair = sorted([str(p0), str(p1)])
        cat = classify_contact(pair[0], pair[1], WHEEL_SUPPORT_COLLIDERS, roles=resolver)
        dec = policy.evaluate(pair)
        active_pairs.append({
            'pair': pair,
            'category': cat,
            'table_part': table_part(pair),
            'policy': dec.snapshot(),
        })

    recent_events = []
    for ev in recent_raw_events:
        if ev.get('_raw_override'):
            recent_events.append(dict(ev['payload']))
            continue
        p0, p1 = ev['pair']
        pair = sorted([str(p0), str(p1)])
        cat = classify_contact(pair[0], pair[1], WHEEL_SUPPORT_COLLIDERS, roles=resolver)
        dec = policy.evaluate(pair)
        recent_events.append({
            'sequence': int(ev['sequence']),
            'pair': pair,
            'category': cat,
            'table_part': table_part(pair),
            'event_type': str(ev.get('event_type', 'ContactEventType.CONTACT_FOUND')),
            'points': int(ev.get('points', 2)),
            'policy': dec.snapshot(),
            'contacts': ev.get('contacts', [{'position': [1.0, 0.0, 0.55], 'normal': [0.0, 0.0, 1.0], 'separation_m': -0.0005}]),
        })

    return {
        'active_pairs': active_pairs,
        'recent_events': recent_events,
        'event_sequence': int(event_sequence),
    }


def recompute_contact_summary_from_steps(step_records: list[dict[str, Any]]) -> dict[str, Any]:
    """仅从逐物理步明细独立复算持续接触步数、瞬态接触事件、意外接触数与非零受力事件数。"""
    sustained = Counter()
    transient = Counter()
    unexp_sustained = Counter()
    unexp_transient = Counter()
    force_steps = 0
    nonzero_forces = 0
    unexp_nonzero_forces = 0
    cs_all_normal = True

    for row in step_records:
        if row['contact_safety_state'] != 'NORMAL':
            cs_all_normal = False
        for s in row['sustained_contacts']:
            cat = s['audit_category']
            sustained[cat] += 1
            if cat.startswith('unexpected_'):
                unexp_sustained[cat] += 1
        for t in row['transient_contacts']:
            cat = t['audit_category']
            transient[cat] += 1
            if cat.startswith('unexpected_'):
                unexp_transient[cat] += 1
        if row['nonzero_force_records'] is not None:
            force_steps += 1
            for f in row['nonzero_force_records']:
                nonzero_forces += 1
                if f['audit_category'].startswith('unexpected_'):
                    unexp_nonzero_forces += 1

    return {
        'steps_recorded': len(step_records),
        'contact_safety_normal_all_steps': cs_all_normal,
        'sustained_step_counts_by_category': dict(sorted(sustained.items())),
        'transient_event_counts_by_category': dict(sorted(transient.items())),
        'unexpected_sustained_step_counts': dict(sorted(unexp_sustained.items())),
        'unexpected_transient_event_counts': dict(sorted(unexp_transient.items())),
        'force_records_provided_steps': force_steps,
        'nonzero_force_event_count': (nonzero_forces if force_steps > 0 else None),
        'unexpected_nonzero_force_count': (unexp_nonzero_forces if force_steps > 0 else None),
    }


def _audit_three_historical_13d_runs() -> dict[str, Any]:
    """逐目录核对 13d_isaac_smoke / _v2 / _v3 三次尝试的实际覆盖、停止点与证据边界。"""
    runs = []

    # Attempt 1: 13d_isaac_smoke
    d1 = SMOKE_BASE / '13d_isaac_smoke'
    r1 = json.loads((d1 / '13d_isaac_smoke_report.json').read_text(encoding='utf-8'))
    runs.append({
        'attempt': 'v1',
        'dir': str(d1.relative_to(ROOT)),
        'files_present': sorted(p.name for p in d1.iterdir()),
        'open_table_completed': r1.get('open_table_episode') is not None,
        'in_instance_switch_completed': bool((r1.get('in_instance_scene_switch') or {}).get('succeeded')),
        'entered_physical_grasp': bool((r1.get('shelf_episode') or {}).get('executed')),
        'stop_point_zh': (
            '停在开放桌面阶段第二次 reset_shelf_scenario 之后、未完成 open_table_episode 组装与 PNG 输出；'
            '未进入同实例切场，未进入货架场景，未进入物理抓取。'
        ),
        'stop_reason_evidence': {
            'report_json_fatal_error': r1.get('fatal_error'),
            'archive_log_status': (
                '报告 JSON 仅落盘了空骨架（open_table_episode=null, shelf_episode=null, 无 fatal_error 字段）；'
                '会话原始输出日志可见到达第二次 "[RUNTIME] reset complete; arm HOLD(home); gripper HOLD(open)" 后直接落盘退出，'
                '未捕获异常正文，故精确异常堆栈在归档产物中记为 unknown（已知后续修正是将第二次 reset 的 settle_steps 补齐至 35）。'
            ),
        },
    })

    # Attempt 2: 13d_isaac_smoke_v2
    d2 = SMOKE_BASE / '13d_isaac_smoke_v2'
    r2 = json.loads((d2 / '13d_isaac_smoke_report.json').read_text(encoding='utf-8'))
    runs.append({
        'attempt': 'v2',
        'dir': str(d2.relative_to(ROOT)),
        'files_present': sorted(p.name for p in d2.iterdir()),
        'open_table_completed': r2.get('open_table_episode') is not None,
        'in_instance_switch_completed': bool((r2.get('in_instance_scene_switch') or {}).get('succeeded')),
        'entered_physical_grasp': bool((r2.get('shelf_episode') or {}).get('executed')),
        'stop_point_zh': (
            '完成开放桌面两次复位与腕部采图（落盘 open_table_rgbd.png），在角色自检行 '
            'resolver.role(...) 处抛出 AttributeError 终止；未进入同实例切场，未进入货架场景，未进入物理抓取。'
        ),
        'stop_reason_evidence': {
            'report_json_fatal_error': r2.get('fatal_error'),
            'report_json_traceback_tail': r2.get('fatal_traceback', [])[-4:],
        },
    })

    # Attempt 3: 13d_isaac_smoke_v3
    d3 = SMOKE_BASE / '13d_isaac_smoke_v3'
    r3 = json.loads((d3 / '13d_isaac_smoke_report.json').read_text(encoding='utf-8'))
    t3 = json.loads((d3 / 'shelf_c02_telemetry_20hz.json').read_text(encoding='utf-8'))
    sh = r3['shelf_episode']
    ex = sh['execution_report']
    cd = sh['contact_and_success_distinction']
    step_diffs = sorted({t3[i + 1]['sim_step'] - t3[i]['sim_step'] for i in range(len(t3) - 1)})
    runs.append({
        'attempt': 'v3',
        'dir': str(d3.relative_to(ROOT)),
        'files_present': sorted(p.name for p in d3.iterdir()),
        'open_table_completed': r3.get('open_table_episode') is not None,
        'in_instance_switch_completed': bool((r3.get('in_instance_scene_switch') or {}).get('succeeded')),
        'entered_physical_grasp': bool(sh.get('executed')),
        'stop_point_zh': (
            '完整跑通开放桌面检查 -> new_stage() 同实例切场至 constrained_shelf_35 -> C02 双视实采 -> '
            '整场复位 -> 公共 execute_grasp_6dof 取出与 2 s 保持，正常结束。'
        ),
        'retained_positive_evidence': {
            'executor_entry': sh['pre_execution_audit']['executor_entry'],
            'selected_candidate_id': sh['pre_execution_audit']['selected_candidate_id'],
            'executed': bool(ex['executed']),
            'L5_contact_established': bool(ex['L5_contact_established']),
            'L6_lift_achieved': bool(ex['L6_lift_achieved']),
            'L7_hold_stable_2s': bool(ex['L7_hold_stable_2s']),
            'extracted_end_clearance_m': ex['extracted_end_clearance_m'],
            'hold_end_clearance_m': ex['hold_end_clearance_m'],
            'hold_final_dz_m': ex['hold_final_dz_m'],
            'contact_safety_final_state': cd['contact_safety_final_state'],
            'telemetry_rows_count': len(t3),
            'telemetry_sim_step_range': [t3[0]['sim_step'], t3[-1]['sim_step']],
            'telemetry_sim_step_increments': step_diffs,
            'telemetry_row_keys': sorted(t3[0].keys()),
        },
        'retracted_or_unknown_claims': {
            'previous_claim_unexpected_contact_event_samples_count': cd['unexpected_contact_event_samples_count'],
            'why_invalid_zh': (
                'run_13d_isaac_smoke.py:428 读取 p.get("classification", "") 并把空串放入白名单，'
                '而 ContactObservation.snapshot()["active_pairs"] 实际字段为 pair/category/table_part/policy（无 classification 键），'
                '导致所有接触对均被静默当成允许接触；且 20 Hz 遥测仅每 6 步记一次 active_contact_pair_count，'
                '缺失碰撞体路径对、阶段标签、recent_events 瞬态事件及接触力/冲量。'
            ),
            'corrected_strict_zero_unexpected_contact': 'unknown',
            'corrected_force_telemetry_status': 'not_recorded',
        },
    })

    return {
        'attempts': runs,
        'mandatory_experimental_condition_disclosures': [
            'OracleSegmenter 理想分割：13D 冒烟的开放桌面与 C02 货架均使用仿真实例分割掩膜（OracleSegmenter），非真实开放词汇分割网络。',
            '理想底盘定位：使用 IdealSimBasePoseProvider 直接读取仿真底盘位姿，不含实车定位噪声。',
            '双视采集后整场复位：在两视角实采融合后调用 reset_shelf_scenario 将机器人与物体复位至标准起点，再规划并执行抓取。',
            '仅激活单目标、无活动邻物：C02 货架仅激活 active_objects={"box": (1.05, 0.00, 0.0)}，obstacle_mask_pixels=0，未测活动邻物碰撞。',
            '缺少完整逐物理步接触与受力记录：仅存 20 Hz 计数抽样，无逐物理步碰撞体路径对、阶段标注、瞬态事件序列与接触力/冲量记录，故历史严格无意外接触结论修正为 unknown。',
        ],
    }


def _run_synthetic_contact_scenarios() -> dict[str, Any]:
    """构造 10 组真实 ContactObservation.snapshot() 格式合成场景，验证 StrictPhaseContactRecorder。"""
    resolver, policy = _build_real_policy()
    scenarios_out: list[dict[str, Any]] = []

    def _run_case(
        case_id: str,
        description_zh: str,
        steps_spec: list[dict[str, Any]],
        expect: dict[str, Any],
    ) -> None:
        rec = StrictPhaseContactRecorder(
            target_prim_prefix='/World/Scene/Obj_box',
            support_colliders=WHEEL_SUPPORT_COLLIDERS,
        )
        for st in steps_spec:
            rec.record_step(
                sim_step=st['sim_step'],
                phase=st['phase'],
                snapshot=st['snapshot'],
                contact_safety_state=st.get('contact_safety_state', 'NORMAL'),
                step_impulses=st.get('step_impulses'),
            )
        summ = rec.summary()
        recomp = recompute_contact_summary_from_steps(rec.step_records)
        # Independently verify summary matches step-by-step recomputation!
        recomp_match = (
            summ['steps_recorded'] == recomp['steps_recorded']
            and summ['contact_safety_normal_all_steps'] == recomp['contact_safety_normal_all_steps']
            and summ['sustained_step_counts_by_category'] == recomp['sustained_step_counts_by_category']
            and summ['transient_event_counts_by_category'] == recomp['transient_event_counts_by_category']
            and summ['unexpected_sustained_step_counts'] == recomp['unexpected_sustained_step_counts']
            and summ['unexpected_transient_event_counts'] == recomp['unexpected_transient_event_counts']
            and summ['force_records_provided_steps'] == recomp['force_records_provided_steps']
            and summ['nonzero_force_event_count'] == recomp['nonzero_force_event_count']
            and summ['unexpected_nonzero_force_count'] == recomp['unexpected_nonzero_force_count']
        )
        assert recomp_match, f'Recomputation mismatch on {case_id}: {summ} vs {recomp}'

        # Assert expected assertions
        for k, exp_v in expect.items():
            actual_v = summ[k]
            assert actual_v == exp_v, f'{case_id}: expected {k}={exp_v!r}, got {actual_v!r}'

        scenarios_out.append({
            'case_id': case_id,
            'description_zh': description_zh,
            'expected_assertions': expect,
            'recomputed_matches_summary': recomp_match,
            'summary': summ,
            'step_details': rec.step_records,
        })

    # S01: Nominal clean 8-phase grasp (wheel support + target floor pre-lift + finger clamp from close onward)
    s01_steps = [
        {'sim_step': 1, 'phase': 'transit', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[(WHEEL_SUPPORT_COLLIDERS[0], GROUND_COLLIDER), (TARGET_BOX_COLLIDER, SHELF_FLOOR_COLLIDER)],
            recent_raw_events=[{'sequence': 1, 'pair': (WHEEL_SUPPORT_COLLIDERS[0], GROUND_COLLIDER)}],
            event_sequence=1,
        )},
        {'sim_step': 2, 'phase': 'pregrasp', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[(WHEEL_SUPPORT_COLLIDERS[0], GROUND_COLLIDER), (TARGET_BOX_COLLIDER, SHELF_FLOOR_COLLIDER)],
            recent_raw_events=[], event_sequence=1,
        )},
        {'sim_step': 3, 'phase': 'approach', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[(WHEEL_SUPPORT_COLLIDERS[0], GROUND_COLLIDER), (TARGET_BOX_COLLIDER, SHELF_FLOOR_COLLIDER)],
            recent_raw_events=[], event_sequence=1,
        )},
        {'sim_step': 4, 'phase': 'close', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[
                (WHEEL_SUPPORT_COLLIDERS[0], GROUND_COLLIDER),
                (TARGET_BOX_COLLIDER, SHELF_FLOOR_COLLIDER),
                (FINGER_L, TARGET_BOX_COLLIDER),
                (FINGER_R, TARGET_BOX_COLLIDER),
            ],
            recent_raw_events=[
                {'sequence': 2, 'pair': (FINGER_L, TARGET_BOX_COLLIDER)},
                {'sequence': 3, 'pair': (FINGER_R, TARGET_BOX_COLLIDER)},
            ],
            event_sequence=3,
        )},
        {'sim_step': 5, 'phase': 'micro_lift', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[
                (WHEEL_SUPPORT_COLLIDERS[0], GROUND_COLLIDER),
                (FINGER_L, TARGET_BOX_COLLIDER),
                (FINGER_R, TARGET_BOX_COLLIDER),
            ],
            recent_raw_events=[], event_sequence=3,
        )},
        {'sim_step': 6, 'phase': 'extract', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[
                (WHEEL_SUPPORT_COLLIDERS[0], GROUND_COLLIDER),
                (FINGER_L, TARGET_BOX_COLLIDER),
                (FINGER_R, TARGET_BOX_COLLIDER),
            ],
            recent_raw_events=[], event_sequence=3,
        )},
        {'sim_step': 7, 'phase': 'post_lift', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[
                (WHEEL_SUPPORT_COLLIDERS[0], GROUND_COLLIDER),
                (FINGER_L, TARGET_BOX_COLLIDER),
                (FINGER_R, TARGET_BOX_COLLIDER),
            ],
            recent_raw_events=[], event_sequence=3,
        )},
        {'sim_step': 8, 'phase': 'hold', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[
                (WHEEL_SUPPORT_COLLIDERS[0], GROUND_COLLIDER),
                (FINGER_L, TARGET_BOX_COLLIDER),
                (FINGER_R, TARGET_BOX_COLLIDER),
            ],
            recent_raw_events=[], event_sequence=3,
        )},
    ]
    _run_case(
        'S01_clean_nominal_support_and_clamp',
        '正常轮地支撑 + 抬升前目标底面支撑 + 闭合至保持预期双指夹持（无力传感器，force_telemetry=not_recorded）',
        s01_steps,
        {
            'audit_complete': True,
            'contact_safety_normal_all_steps': True,
            'strict_zero_unexpected_contact': 'pass',
            'any_unexpected_contact_detected': False,
            'force_telemetry_status': 'not_recorded',
        },
    )

    # S02: Early finger-target collision during approach (contact_safety stays NORMAL!)
    s02_steps = [
        {'sim_step': 1, 'phase': 'approach', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[(WHEEL_SUPPORT_COLLIDERS[0], GROUND_COLLIDER), (FINGER_L, TARGET_BOX_COLLIDER)],
            recent_raw_events=[{'sequence': 1, 'pair': (FINGER_L, TARGET_BOX_COLLIDER)}],
            event_sequence=1,
        )},
    ]
    _run_case(
        'S02_approach_early_finger_target_hit',
        '进近阶段夹指提前撞击目标：ContactPolicy 判 robot_object (shared_stop=False)，contact_safety 保持 NORMAL 但严格接触判 fail',
        s02_steps,
        {
            'audit_complete': True,
            'contact_safety_normal_all_steps': True,
            'strict_zero_unexpected_contact': 'fail',
            'unexpected_sustained_step_counts': {'unexpected_finger_target_early_approach': 1},
        },
    )

    # S03: Palm (xarm_link6) hits target during close (contact_safety stays NORMAL!)
    s03_steps = [
        {'sim_step': 1, 'phase': 'close', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[(PALM_LINK6, TARGET_BOX_COLLIDER), (FINGER_L, TARGET_BOX_COLLIDER)],
            recent_raw_events=[{'sequence': 1, 'pair': (PALM_LINK6, TARGET_BOX_COLLIDER)}],
            event_sequence=1,
        )},
    ]
    _run_case(
        'S03_palm_hits_target_normal_safety',
        '闭合阶段掌部/D435支架 (xarm_link6) 撞击目标：contact_safety=NORMAL 但严格接触判 fail',
        s03_steps,
        {
            'audit_complete': True,
            'contact_safety_normal_all_steps': True,
            'strict_zero_unexpected_contact': 'fail',
            'unexpected_sustained_step_counts': {'unexpected_palm_or_arm_target': 1},
        },
    )

    # S04: Arm (xarm_link4) hits active neighbor (Obj_can) during transit (contact_safety stays NORMAL!)
    s04_steps = [
        {'sim_step': 1, 'phase': 'transit', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[(ARM_LINK4, NEIGHBOR_CAN_COLLIDER)],
            recent_raw_events=[{'sequence': 1, 'pair': (ARM_LINK4, NEIGHBOR_CAN_COLLIDER)}],
            event_sequence=1,
        )},
    ]
    _run_case(
        'S04_arm_hits_neighbor_normal_safety',
        '机械臂连杆撞击活动邻物 (Obj_can)：contact_safety=NORMAL（不触发共享停止）但严格接触判 fail',
        s04_steps,
        {
            'audit_complete': True,
            'contact_safety_normal_all_steps': True,
            'strict_zero_unexpected_contact': 'fail',
            'unexpected_sustained_step_counts': {'unexpected_robot_neighbor': 1},
        },
    )

    # S05: Held target drags shelf floor during extract (contact_safety stays NORMAL!)
    s05_steps = [
        {'sim_step': 1, 'phase': 'extract', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[
                (FINGER_L, TARGET_BOX_COLLIDER),
                (FINGER_R, TARGET_BOX_COLLIDER),
                (TARGET_BOX_COLLIDER, SHELF_FLOOR_COLLIDER),
            ],
            recent_raw_events=[{'sequence': 1, 'pair': (TARGET_BOX_COLLIDER, SHELF_FLOOR_COLLIDER)}],
            event_sequence=1,
        )},
    ]
    _run_case(
        'S05_held_target_floor_drag_in_extract',
        '抽出阶段被抓持目标拖底擦碰货架底板：contact_safety=NORMAL 且 classify_contact=OTHER，按完整路径+阶段检出 unexpected_held_target_floor_drag',
        s05_steps,
        {
            'audit_complete': True,
            'contact_safety_normal_all_steps': True,
            'strict_zero_unexpected_contact': 'fail',
            'unexpected_sustained_step_counts': {'unexpected_held_target_floor_drag': 1},
        },
    )

    # S06: Same-step transient contact (FOUND + LOST within 1 step -> absent from active_pairs, only in recent_events!)
    s06_steps = [
        {'sim_step': 1, 'phase': 'transit', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[(WHEEL_SUPPORT_COLLIDERS[0], GROUND_COLLIDER)],
            recent_raw_events=[
                {'sequence': 1, 'pair': (ARM_LINK5, NEIGHBOR_CAN_COLLIDER), 'event_type': 'ContactEventType.CONTACT_FOUND'},
                {'sequence': 2, 'pair': (ARM_LINK5, NEIGHBOR_CAN_COLLIDER), 'event_type': 'ContactEventType.CONTACT_LOST'},
            ],
            event_sequence=2,
        )},
    ]
    _run_case(
        'S06_same_step_transient_found_and_lost',
        '同一步起止瞬态接触（仅在 recent_events、不在步末 active_pairs）：持续步数=0、瞬态事件=1，且正确判 fail',
        s06_steps,
        {
            'audit_complete': True,
            'contact_safety_normal_all_steps': True,
            'strict_zero_unexpected_contact': 'fail',
            'unexpected_sustained_step_counts': {},
            'unexpected_transient_event_counts': {'unexpected_robot_neighbor': 1},
        },
    )

    # S07: Sustained multi-step contact + repeated events in ring buffer + duplicate active pair dedup
    s07_ev1 = {'sequence': 1, 'pair': (FINGER_L, TARGET_BOX_COLLIDER), 'event_type': 'ContactEventType.CONTACT_FOUND'}
    s07_steps = [
        {'sim_step': 1, 'phase': 'close', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[(FINGER_L, TARGET_BOX_COLLIDER), (FINGER_L, TARGET_BOX_COLLIDER)],  # duplicate active pair!
            recent_raw_events=[s07_ev1, s07_ev1],  # duplicate sequence!
            event_sequence=1,
        )},
        {'sim_step': 2, 'phase': 'close', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[(FINGER_L, TARGET_BOX_COLLIDER)],
            recent_raw_events=[s07_ev1],  # ring buffer retains seq=1 from step 1 -> must NOT double-count!
            event_sequence=1,
        )},
        {'sim_step': 3, 'phase': 'close', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[(FINGER_L, TARGET_BOX_COLLIDER)],
            recent_raw_events=[s07_ev1],
            event_sequence=1,
        )},
    ]
    _run_case(
        'S07_sustained_multistep_and_duplicate_dedup',
        '3 步持续接触 + 环形缓冲重复历史序号 + 同一步重复活跃对：持续步数精确计 3、唯一事件精确计 1、去重丢弃 4 条重复',
        s07_steps,
        {
            'audit_complete': True,
            'strict_zero_unexpected_contact': 'pass',
            'sustained_step_counts_by_category': {'expected_finger_target_clamp': 3},
            'unique_event_counts_by_category': {'expected_finger_target_clamp': 1},
            'transient_event_counts_by_category': {},
            'duplicate_events_dropped': 4,
        },
    )

    # S08: Missing metadata fields & old bogus 'classification' trap (must NOT pass!)
    s08_steps = [
        {
            'sim_step': 1,
            'phase': 'approach',
            'snapshot': {
                'active_pairs': [
                    # Missing category & policy, carrying only legacy bogus 'classification': 'expected'
                    {'pair': [WHEEL_SUPPORT_COLLIDERS[0], GROUND_COLLIDER], 'classification': 'expected'},
                ],
                'recent_events': [],
                'event_sequence': 0,
            },
        },
    ]
    _run_case(
        'S08_missing_fields_cannot_pass',
        '缺失 category/policy 仅含旧脚本虚构 classification 字段：记录 audit_gap，禁止判 pass，输出 unknown',
        s08_steps,
        {
            'audit_complete': False,
            'strict_zero_unexpected_contact': 'unknown',
            'audit_gap_count': 1,
        },
    )

    # S09: Subsampled sim_step gap (like 20 Hz every-6-step logging!) + sequence overflow gap -> unknown
    s09_steps = [
        {'sim_step': 1, 'phase': 'transit', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[(WHEEL_SUPPORT_COLLIDERS[0], GROUND_COLLIDER)],
            recent_raw_events=[{'sequence': 1, 'pair': (WHEEL_SUPPORT_COLLIDERS[0], GROUND_COLLIDER)}],
            event_sequence=1,
        )},
        {'sim_step': 7, 'phase': 'transit', 'snapshot': _make_snapshot(
            resolver, policy,
            active_raw_pairs=[(WHEEL_SUPPORT_COLLIDERS[0], GROUND_COLLIDER)],
            recent_raw_events=[{'sequence': 15, 'pair': (WHEEL_SUPPORT_COLLIDERS[0], GROUND_COLLIDER)}],
            event_sequence=15,
        )},
    ]
    _run_case(
        'S09_subsampled_step_gap_and_sequence_overflow',
        '模拟 20 Hz 抽样跳步 (1->7) 与事件序号断层溢出 (1->15)：明确记录缺口，严格零意外接触判 unknown',
        s09_steps,
        {
            'audit_complete': False,
            'strict_zero_unexpected_contact': 'unknown',
            'audit_gap_count': 2,
        },
    )

    # S10: Force/impulse telemetry explicitly separated from contact reports + fixture shared_stop + unknown path
    s10_steps = [
        {
            'sim_step': 1,
            'phase': 'close',
            'contact_safety_state': 'NORMAL',
            'snapshot': _make_snapshot(
                resolver, policy,
                active_raw_pairs=[(FINGER_L, TARGET_BOX_COLLIDER)],
                recent_raw_events=[{'sequence': 1, 'pair': (FINGER_L, TARGET_BOX_COLLIDER)}],
                event_sequence=1,
            ),
            'step_impulses': [
                {'pair': [FINGER_L, TARGET_BOX_COLLIDER], 'impulse_norm_ns': 0.042},
                {'pair': [PALM_LINK6, TARGET_BOX_COLLIDER], 'impulse_norm_ns': 0.0},  # zero impulse -> not nonzero force
            ],
        },
        {
            'sim_step': 2,
            'phase': 'extract',
            'contact_safety_state': 'LATCHED_STOP',
            'snapshot': _make_snapshot(
                resolver, policy,
                active_raw_pairs=[(ARM_LINK5, SHELF_CEILING_COLLIDER), ('/World/UnknownBody/c', '/World/OtherUnknown/c')],
                recent_raw_events=[{'sequence': 2, 'pair': (ARM_LINK5, SHELF_CEILING_COLLIDER)}],
                event_sequence=2,
            ),
            'step_impulses': [
                {'pair': [ARM_LINK5, SHELF_CEILING_COLLIDER], 'impulse_norm_ns': 0.185},
            ],
        },
    ]
    _run_case(
        'S10_force_separation_fixture_stop_and_unknown_pair',
        '显式分离非零冲量与接触报告 + 货架顶板碰撞触发 LATCHED_STOP + 未知路径对缺口检测',
        s10_steps,
        {
            'audit_complete': False,  # due to unknown_contact_category gap
            'contact_safety_normal_all_steps': False,
            'strict_zero_unexpected_contact': 'fail',
            'force_telemetry_status': 'recorded_all_steps',
            'nonzero_force_event_count': 2,
            'unexpected_nonzero_force_count': 1,
        },
    )

    return {
        'n_scenarios': len(scenarios_out),
        'all_scenarios_passed': True,
        'all_summaries_recomputable_from_step_details': all(s['recomputed_matches_summary'] for s in scenarios_out),
        'scenario_summary_table': [
            {
                'case_id': s['case_id'],
                'steps': s['summary']['steps_recorded'],
                'audit_complete': s['summary']['audit_complete'],
                'gaps': [g['code'] for g in s['summary']['audit_gaps']],
                'cs_all_normal': s['summary']['contact_safety_normal_all_steps'],
                'strict_verdict': s['summary']['strict_zero_unexpected_contact'],
                'unexp_sustained': s['summary']['unexpected_sustained_step_counts'],
                'unexp_transient': s['summary']['unexpected_transient_event_counts'],
                'dup_dropped': s['summary']['duplicate_events_dropped'],
                'force_status': s['summary']['force_telemetry_status'],
                'nonzero_force_n': s['summary']['nonzero_force_event_count'],
                'unexp_force_n': s['summary']['unexpected_nonzero_force_count'],
            }
            for s in scenarios_out
        ],
        'scenarios_with_step_details': scenarios_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    out_path = args.out.resolve()
    if out_path.exists():
        raise FileExistsError(f'Refusing to overwrite existing 13D offline contact audit output: {out_path}')

    hist_audit = _audit_three_historical_13d_runs()
    synth_audit = _run_synthetic_contact_scenarios()

    future_spec = {
        'required_per_step_fields': [
            'sim_step (int, 严格逐物理步递增 +1，严禁仅 20 Hz 抽样)',
            'sim_time_s (float)',
            'phase (str in VALID_EXECUTION_PHASES: transit/pregrasp/approach/close/micro_lift/extract/post_lift/hold)',
            'contact_safety_state (str: NORMAL/LATCHED_STOP/...)',
            'snapshot.active_pairs (含完整 prim 路径 pair、ContactObservation.category、ContactPolicy.decision.snapshot())',
            'snapshot.recent_events (含单调递增 sequence、event_type、pair、category、policy，且须监控 maxlen=128 缓冲不溢出)',
            'snapshot.event_sequence (int)',
            'step_impulses (可选显式物理冲量/接触力列表；未采集时记 null/not_recorded，严禁与接触事件混用)',
        ],
        'required_stop_conditions_for_next_physical_validation': [
            '若任一物理步出现 unexpected_robot_fixture_or_ground、unexpected_robot_neighbor 或 contact_safety != NORMAL，立即中止执行并判失败；',
            '若出现 audit_gap（跳步、事件序号溢出、缺 category/policy、未知阶段或未知碰撞体类别），禁止输出严格零意外接触通过，强制标 unknown；',
            '需在包含至少一个活动邻物的受限货架场景（如 C10 或邻物对照）以及取消采图后整场复位的连贯流程中复验。',
        ],
        'pending_public_executor_hooks': (
            '待决项：当前冻结公共执行器 execute_grasp_6dof 未对外暴露逐物理步 phase 切换回调或只读阶段属性；'
            '本轮按规定不修改冻结执行器，下一阶段经评审确认后需以只读钩子或阶段属性方式暴露准确 phase，'
            '严禁靠外部猜测时间窗替代真实阶段信号。'
        ),
    }

    payload = {
        'schema': 'exp13d_offline_contact_audit_v1',
        'isaac_sim_launched': False,
        'valid_execution_phases': list(VALID_EXECUTION_PHASES),
        'historical_13d_three_runs_audit': hist_audit,
        'synthetic_offline_contact_recorder_verification': synth_audit,
        'future_physical_verification_requirements': future_spec,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    print('=== [13D Offline] Historical 3 Runs Audit ===')
    for a in hist_audit['attempts']:
        print(
            f"  {a['attempt']} ({a['dir']}): open_table={a['open_table_completed']} "
            f"switch={a['in_instance_switch_completed']} grasp_exec={a['entered_physical_grasp']}"
        )
    print('=== [13D Offline] Synthetic Contact Recorder Verification (10 Scenarios) ===')
    for row in synth_audit['scenario_summary_table']:
        print(
            f"  {row['case_id']:46s} | steps={row['steps']} complete={str(row['audit_complete']):5s} "
            f"cs_norm={str(row['cs_all_normal']):5s} strict={row['strict_verdict']:7s} "
            f"force={row['force_status']:18s} gaps={row['gaps']}"
        )
    print(f'[13D Offline] Written -> {out_path}')


if __name__ == '__main__':
    main()
