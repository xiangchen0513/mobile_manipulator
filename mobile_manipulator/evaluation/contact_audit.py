"""物理执行阶段接触审计器（从历史实验脚本抽取的公共审计组件）。

来源与版本说明：
- 抽取自 `launch/experiments/exp04_batch1_diag/capture_and_verify_batch1_isaac.py::PhaseContactAuditor`
  （版本基线：`exp04_batch1_diag_v1`，历史实验脚本保持原封不动以确保零回归）；
- 完整保留阶段分类逻辑、`(phase, category, pair)` 去重、事件序列号 `last_seq` 推进、计数与 `summary()` 契约。
"""
from __future__ import annotations

import math
from typing import Any

PHASE_CONTACT_AUDITOR_ORIGIN = 'launch/experiments/exp04_batch1_diag/capture_and_verify_batch1_isaac.py'
PHASE_CONTACT_AUDITOR_VERSION = 'exp04_batch1_diag_v1'


class PhaseContactAuditor:
    """订阅/采集每步 PhysX contact_obs，按执行阶段区分预期夹持接触与非预期碰撞。"""

    def __init__(self, runtime, target_prim_prefix: str):
        self.runtime = runtime
        self.target_prefix = str(target_prim_prefix)
        self.support_colliders = set(runtime.collision_observer.support_colliders)
        self.phase = 'init'
        self.last_seq = int(runtime.collision_observer.event_sequence)
        self.counts: dict[str, int] = {}
        self.unexpected_examples: list[dict[str, Any]] = []
        self._seen_phase_pairs: set[tuple[str, str, str]] = set()

    def set_phase(self, phase: str):
        self.phase = str(phase)

    def _classify_pair(self, p0: str, p1: str) -> str:
        # 跳过机器人自碰与正常车轮支承
        if p0.startswith('/World/Robot/') and p1.startswith('/World/Robot/'):
            return 'robot_self_deferred'
        if (p0 in self.support_colliders and p1.startswith('/World/Ground/')) or (
            p1 in self.support_colliders and p0.startswith('/World/Ground/')
        ):
            return 'expected_wheel_ground'

        is_r0 = p0.startswith('/World/Robot/')
        is_r1 = p1.startswith('/World/Robot/')
        if is_r0 or is_r1:
            rob, oth = (p0, p1) if is_r0 else (p1, p0)
            body = rob.split('/')[3] if len(rob.split('/')) > 3 else rob
            is_finger = body in ('xarm_left_finger', 'xarm_right_finger')
            if oth.startswith(self.target_prefix + '/') or oth == self.target_prefix:
                if is_finger:
                    if self.phase in ('close', 'micro_lift', 'extract', 'post_lift', 'hold'):
                        return 'expected_finger_target_clamp'
                    if self.phase == 'approach':
                        return 'finger_target_during_approach'
                    return 'unexpected_finger_target_pre'
                return 'unexpected_palm_or_arm_target'
            if oth.startswith('/World/Scene/Obj_') or oth.startswith('/World/Scene/Obs_'):
                return 'unexpected_robot_neighbor'
            return 'unexpected_robot_fixture'

        # 物体-物体 / 物体-静态结构
        is_t0 = p0.startswith(self.target_prefix + '/') or p0 == self.target_prefix
        is_t1 = p1.startswith(self.target_prefix + '/') or p1 == self.target_prefix
        if is_t0 or is_t1:
            oth = p1 if is_t0 else p0
            if oth.startswith('/World/Scene/Obj_') or oth.startswith('/World/Scene/Obs_'):
                return 'unexpected_held_target_neighbor'
            if '/Floor' in oth or '/Top' in oth:
                if self.phase in ('extract', 'post_lift', 'hold'):
                    return 'unexpected_held_target_floor_drag'
                return 'expected_target_support_floor'
            return 'unexpected_held_target_fixture'
        return 'other_scene_static'

    def poll(self):
        obs = self.runtime.collision_observer
        # 1) 检查新事件（防漏 1 步瞬态接触）
        for ev in list(obs.recent_events):
            seq = int(ev.get('sequence', 0))
            if seq <= self.last_seq:
                continue
            self.last_seq = seq
            pair = ev.get('pair', [])
            if len(pair) == 2:
                self._record(pair[0], pair[1])
        # 2) 检查当前持续活跃接触
        for pair in list(obs.active.keys()):
            if len(pair) == 2:
                self._record(pair[0], pair[1])

    def _record(self, a: str, b: str):
        p0, p1 = (a, b) if a <= b else (b, a)
        cat = self._classify_pair(p0, p1)
        self.counts[cat] = self.counts.get(cat, 0) + 1
        key = (self.phase, cat, f'{p0} <-> {p1}')
        if cat.startswith('unexpected_') or cat == 'finger_target_during_approach':
            if key not in self._seen_phase_pairs and len(self.unexpected_examples) < 40:
                self._seen_phase_pairs.add(key)
                self.unexpected_examples.append(dict(phase=self.phase, category=cat, pair=[p0, p1]))

    def summary(self) -> dict[str, Any]:
        unexp_keys = [k for k in self.counts if k.startswith('unexpected_')]
        return dict(
            expected_finger_target_clamp_steps=int(self.counts.get('expected_finger_target_clamp', 0)),
            finger_target_during_approach_steps=int(self.counts.get('finger_target_during_approach', 0)),
            unexpected_counts={k: int(self.counts[k]) for k in sorted(unexp_keys)},
            any_unexpected_contact=bool(len(unexp_keys) > 0),
            unexpected_examples=list(self.unexpected_examples),
        )


VALID_EXECUTION_PHASES: tuple[str, ...] = (
    'observe',
    'init',
    'preopen',
    'transit',
    'pregrasp',
    'approach',
    'close',
    'micro_lift',
    'extract',
    'post_lift',
    'hold',
)

_EXPECTED_CONTACT_CATEGORIES: frozenset[str] = frozenset({
    'expected_wheel_ground',
    'expected_target_support_floor',
    'expected_finger_target_clamp',
    'expected_non_target_scene_ground_rest',
    'expected_inactive_parked_ground_rest',
    'expected_fixture_ground_support',
    'expected_neighbor_support_rest',
    'other_scene_static',
    'robot_self_deferred',
})

DEFAULT_LEGAL_SUPPORT_PREFIXES: tuple[str, ...] = (
    '/World/Scene/Table',
    '/World/Scene/Shelf',
    '/World/Scene/ShelfTop',
)


class StrictPhaseContactRecorder:
    """实验侧严格逐步接触记录与离线审计器（不修改任何正式执行器或保护逻辑）。

    设计契约（直接对齐 ContactObservation.snapshot() 真实格式）：
    1. 严格读取真实字段 `active_pairs` / `recent_events` / `event_sequence` 中的 `pair` / `category` / `policy`，
       绝不读取不存在字段或把缺失字段/未知类别当作安全；
    2. 按物理步 `sim_step`、任务阶段 `phase`、规范排序完整碰撞体路径对与事件序号 `sequence` 严格去重，
       显式区分：
       - 接触事件（含同一步起止的瞬态接触，仅出现在 `recent_events` 而不在 `active_pairs`）；
       - 持续接触步数（出现在 `active_pairs` 的每步计数）；
       - 非零受力/冲量记录（仅在显式提供 `step_impulses` 时统计，缺失时显式标记 `not_recorded`，绝不伪造）；
    3. 严禁将 `contact_safety == 'NORMAL'` 等同于严格零意外接触（例如掌部/臂身碰目标或邻物在默认策略下可不触发共享停止）；
    4. 出现字段缺失、步号跳跃、事件环形缓冲溢出、未知阶段或未知类别时，强制 `audit_complete=False` 且
       `strict_zero_unexpected_contact='unknown'`（若已检出明确意外接触则为 `'fail'`）。
    """

    def __init__(
        self,
        *,
        target_prim_prefix: str,
        support_colliders: set[str] | tuple[str, ...] | list[str] = (),
        initial_event_sequence: int = 0,
        inactive_parked_prefixes: set[str] | tuple[str, ...] | list[str] | None = None,
        active_neighbor_prefixes: set[str] | tuple[str, ...] | list[str] | None = None,
        legal_support_prefixes: set[str] | tuple[str, ...] | list[str] = DEFAULT_LEGAL_SUPPORT_PREFIXES,
        strict_object_activation_audit: bool = False,
    ) -> None:
        self.target_prefix = str(target_prim_prefix).rstrip('/')
        self.support_colliders = set(str(p) for p in support_colliders)
        self.inactive_parked_prefixes = (
            {str(p).rstrip('/') for p in inactive_parked_prefixes}
            if inactive_parked_prefixes is not None else None
        )
        self.active_neighbor_prefixes = (
            {str(p).rstrip('/') for p in active_neighbor_prefixes}
            if active_neighbor_prefixes is not None else None
        )
        self.legal_support_prefixes = tuple(str(p).rstrip('/') for p in legal_support_prefixes)
        # 一旦调用方显式提供激活/停放前缀，或启用 strict_object_activation_audit，即强制区分活动邻物/停放物/未知状态
        self.strict_object_activation_audit = bool(
            strict_object_activation_audit
            or inactive_parked_prefixes is not None
            or active_neighbor_prefixes is not None
        )
        self.last_seq = int(initial_event_sequence)
        self.last_sim_step: int | None = None
        self.seen_sequences: set[int] = set()

        self.steps_recorded: int = 0
        self.contact_safety_normal_all_steps: bool = True
        self.contact_safety_non_normal_steps: list[dict[str, Any]] = []
        self.audit_gaps: list[dict[str, Any]] = []
        self.step_records: list[dict[str, Any]] = []

        # Separate accounting tables
        self.sustained_step_counts: dict[str, int] = {}
        self.transient_event_counts: dict[str, int] = {}
        self.unique_event_counts: dict[str, int] = {}
        self.duplicate_events_dropped: int = 0
        self.unexpected_events_detail: list[dict[str, Any]] = []
        self.force_records_provided_steps: int = 0
        self.nonzero_force_events: list[dict[str, Any]] = []

    @staticmethod
    def _is_valid_prim_path(val: Any) -> bool:
        return isinstance(val, str) and val.startswith('/') and len(val) > 1 and '//' not in val

    @staticmethod
    def _matches_any_prefix(path: str, prefixes: set[str] | tuple[str, ...] | None) -> bool:
        if not prefixes:
            return False
        for pref in prefixes:
            if not pref:
                continue
            if path == pref or path.startswith(pref + '/'):
                return True
        return False

    def classify_pair(self, p0: str, p1: str, *, phase: str, policy: dict[str, Any] | None) -> str:
        """按完整碰撞体路径、当前任务阶段与 ContactPolicy 结果严格分类。"""
        a, b = (p0, p1) if p0 <= p1 else (p1, p0)
        if phase not in VALID_EXECUTION_PHASES:
            return 'unknown_phase_contact'
        if not (self._is_valid_prim_path(a) and self._is_valid_prim_path(b)):
            return 'unknown_invalid_path'

        if a.startswith('/World/Robot/') and b.startswith('/World/Robot/'):
            return 'robot_self_deferred'
        if (a in self.support_colliders and b.startswith('/World/Ground/')) or (
            b in self.support_colliders and a.startswith('/World/Ground/')
        ):
            return 'expected_wheel_ground'

        is_r0 = a.startswith('/World/Robot/')
        is_r1 = b.startswith('/World/Robot/')
        if is_r0 or is_r1:
            rob, oth = (a, b) if is_r0 else (b, a)
            parts = rob.split('/')
            body = parts[3] if len(parts) > 3 else rob
            is_finger = body in ('xarm_left_finger', 'xarm_right_finger')
            if oth == self.target_prefix or oth.startswith(self.target_prefix + '/'):
                if is_finger:
                    if phase in ('close', 'micro_lift', 'extract', 'post_lift', 'hold'):
                        return 'expected_finger_target_clamp'
                    if phase == 'approach':
                        return 'unexpected_finger_target_early_approach'
                    return 'unexpected_finger_target_pre_approach'
                return 'unexpected_palm_or_arm_target'
            if oth.startswith('/World/Scene/Obj_') or oth.startswith('/World/Scene/Obs_'):
                return 'unexpected_robot_neighbor'
            if oth.startswith('/World/Scene/') or oth.startswith('/World/Ground/'):
                return 'unexpected_robot_fixture_or_ground'
            if isinstance(policy, dict) and bool(policy.get('shared_stop')):
                return 'unexpected_policy_shared_stop'
            return 'unknown_robot_contact'

        is_t0 = a == self.target_prefix or a.startswith(self.target_prefix + '/')
        is_t1 = b == self.target_prefix or b.startswith(self.target_prefix + '/')
        if is_t0 or is_t1:
            oth = b if is_t0 else a
            if oth.startswith('/World/Scene/Obj_') or oth.startswith('/World/Scene/Obs_'):
                return 'unexpected_held_target_neighbor'
            if '/Floor' in oth or '/Top' in oth:
                if phase in ('extract', 'post_lift', 'hold'):
                    return 'unexpected_held_target_floor_drag'
                return 'expected_target_support_floor'
            if oth.startswith('/World/Scene/'):
                return 'unexpected_held_target_fixture'
            if oth.startswith('/World/Ground/'):
                return 'unexpected_held_target_ground_drop'
            return 'unknown_target_contact'

        if a.startswith('/World/Scene/') and b.startswith('/World/Scene/'):
            if self.strict_object_activation_audit:
                a_nb = self._matches_any_prefix(a, self.active_neighbor_prefixes)
                b_nb = self._matches_any_prefix(b, self.active_neighbor_prefixes)
                if a_nb or b_nb:
                    oth = b if a_nb else a
                    if '/Floor' in oth or '/Top' in oth or self._matches_any_prefix(oth, self.legal_support_prefixes):
                        return 'expected_neighbor_support_rest'
            return 'other_scene_static'

        if (a.startswith('/World/Ground/') and b.startswith('/World/Scene/')) or (
            b.startswith('/World/Ground/') and a.startswith('/World/Scene/')
        ):
            scene_p = b if a.startswith('/World/Ground/') else a
            if not self.strict_object_activation_audit:
                # 历史兼容路径（仅在未声明对象激活状态且未开启严格模式时保持 exp13 语义）
                return 'expected_non_target_scene_ground_rest'
            # 严格模式（R3.6）：显式区分合法支撑结构、已确认未激活停放物、活动非目标邻物跌落与激活态未知对象
            if self._matches_any_prefix(scene_p, self.legal_support_prefixes):
                return 'expected_fixture_ground_support'
            if self._matches_any_prefix(scene_p, self.active_neighbor_prefixes):
                return 'unexpected_active_neighbor_ground_drop'
            if self._matches_any_prefix(scene_p, self.inactive_parked_prefixes):
                return 'expected_inactive_parked_ground_rest'
            # 严禁在不知是否激活时默认归为安全停放！
            return 'unknown_activation_scene_ground_contact'
        return 'unknown_contact_category'

    def _add_gap(self, sim_step: int, phase: str, code: str, detail: str) -> None:
        self.audit_gaps.append({
            'sim_step': int(sim_step),
            'phase': str(phase),
            'code': str(code),
            'detail': str(detail),
        })

    def record_step(
        self,
        *,
        sim_step: int,
        phase: str,
        snapshot: dict[str, Any] | None,
        contact_safety_state: str | None = None,
        step_impulses: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """摄入单物理步真实格式接触快照，返回该步可独立复算的明细记录。"""
        step_i = int(sim_step)
        ph = str(phase)
        self.steps_recorded += 1

        if self.last_sim_step is not None:
            if step_i <= self.last_sim_step:
                self._add_gap(step_i, ph, 'non_monotonic_sim_step', f'prev={self.last_sim_step}, cur={step_i}')
            elif step_i - self.last_sim_step > 1:
                self._add_gap(
                    step_i, ph, 'sim_step_gap_subsampled',
                    f'skipped {step_i - self.last_sim_step - 1} physics step(s) between {self.last_sim_step} and {step_i}',
                )
        self.last_sim_step = step_i

        if ph not in VALID_EXECUTION_PHASES:
            self._add_gap(step_i, ph, 'unknown_phase', f'phase={ph!r} not in {VALID_EXECUTION_PHASES}')

        if contact_safety_state is None or not isinstance(contact_safety_state, str) or not contact_safety_state.strip():
            self._add_gap(step_i, ph, 'missing_contact_safety_state', 'contact_safety_state is missing')
            cs_state = 'MISSING'
        else:
            cs_state = str(contact_safety_state)
            if cs_state != 'NORMAL':
                self.contact_safety_normal_all_steps = False
                self.contact_safety_non_normal_steps.append({'sim_step': step_i, 'phase': ph, 'state': cs_state})

        step_sustained: list[dict[str, Any]] = []
        step_transient: list[dict[str, Any]] = []
        step_forces: list[dict[str, Any]] = []
        raw_ev_seq_recorded: int | None = None
        observed_new_seqs_list: list[int] = []

        if not isinstance(snapshot, dict):
            self._add_gap(step_i, ph, 'missing_snapshot', f'snapshot is {type(snapshot).__name__}')
        else:
            for req in ('active_pairs', 'recent_events', 'event_sequence'):
                if req not in snapshot or snapshot[req] is None:
                    self._add_gap(step_i, ph, 'missing_snapshot_field', f'missing required key {req!r}')

            raw_active = snapshot.get('active_pairs')
            raw_events = snapshot.get('recent_events')
            ev_seq_top = snapshot.get('event_sequence')

            ev_seq_valid = (type(ev_seq_top) is int and ev_seq_top >= 0)
            if 'event_sequence' in snapshot and snapshot['event_sequence'] is not None:
                if not ev_seq_valid:
                    self._add_gap(
                        step_i, ph, 'invalid_event_sequence_counter',
                        f'event_sequence must be non-negative int, got {type(ev_seq_top).__name__} ({ev_seq_top!r})',
                    )
                else:
                    raw_ev_seq_recorded = int(ev_seq_top)
                    if ev_seq_top < self.last_seq:
                        self._add_gap(
                            step_i, ph, 'event_sequence_regressed',
                            f'event_sequence={ev_seq_top} < last_seq={self.last_seq}',
                        )

            # 1) Active sustained contacts at step end (strict container check + canonical pair dedup)
            active_pair_set: set[tuple[str, str]] = set()
            if 'active_pairs' in snapshot and snapshot['active_pairs'] is not None:
                if not isinstance(raw_active, list):
                    self._add_gap(
                        step_i, ph, 'invalid_active_pairs_container',
                        f'active_pairs must be list, got {type(raw_active).__name__}',
                    )
                else:
                    for idx_a, entry in enumerate(raw_active):
                        if not isinstance(entry, dict):
                            self._add_gap(step_i, ph, 'invalid_active_entry', f'active_pairs[{idx_a}] not dict')
                            continue
                        pair = entry.get('pair')
                        cat_obs = entry.get('category')
                        pol = entry.get('policy')
                        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                            self._add_gap(step_i, ph, 'invalid_active_pair', f'active_pairs[{idx_a}].pair={pair!r}')
                            continue
                        if not isinstance(cat_obs, str) or not cat_obs.strip() or not isinstance(pol, dict):
                            self._add_gap(
                                step_i, ph, 'missing_contact_metadata',
                                f'active_pairs[{idx_a}] missing category/policy (category={cat_obs!r}, policy={type(pol).__name__})',
                            )
                        p0, p1 = (str(pair[0]), str(pair[1])) if str(pair[0]) <= str(pair[1]) else (str(pair[1]), str(pair[0]))
                        canon = (p0, p1)
                        if canon in active_pair_set:
                            self.duplicate_events_dropped += 1
                            continue
                        active_pair_set.add(canon)
                        audit_cat = self.classify_pair(p0, p1, phase=ph, policy=(pol if isinstance(pol, dict) else None))
                        self.sustained_step_counts[audit_cat] = self.sustained_step_counts.get(audit_cat, 0) + 1
                        rec_item = {
                            'sim_step': step_i,
                            'phase': ph,
                            'kind': 'sustained_active',
                            'pair': [p0, p1],
                            'obs_category': cat_obs,
                            'policy_reason': pol.get('reason') if isinstance(pol, dict) else None,
                            'policy_shared_stop': bool(pol.get('shared_stop')) if isinstance(pol, dict) else None,
                            'audit_category': audit_cat,
                        }
                        step_sustained.append(rec_item)
                        if audit_cat.startswith('unexpected_'):
                            self.unexpected_events_detail.append(rec_item)
                        elif audit_cat.startswith('unknown_'):
                            self._add_gap(step_i, ph, audit_cat, f'unclassified active pair {[p0, p1]}')

            # 2) Recent contact events (strict container check + exact sequence continuity + same-step transients)
            if 'recent_events' in snapshot and snapshot['recent_events'] is not None:
                if not isinstance(raw_events, list):
                    self._add_gap(
                        step_i, ph, 'invalid_recent_events_container',
                        f'recent_events must be list, got {type(raw_events).__name__}',
                    )
                else:
                    observed_new_seqs: set[int] = set()
                    step_ev_pairs_seen: set[tuple[str, str]] = set()
                    for idx_e, ev in enumerate(raw_events):
                        if not isinstance(ev, dict):
                            self._add_gap(step_i, ph, 'invalid_event_entry', f'recent_events[{idx_e}] not dict')
                            continue
                        seq_raw = ev.get('sequence')
                        if type(seq_raw) is not int or seq_raw <= 0:
                            self._add_gap(step_i, ph, 'missing_or_invalid_sequence', f'recent_events[{idx_e}].sequence={seq_raw!r}')
                            continue
                        if seq_raw <= self.last_seq or seq_raw in self.seen_sequences:
                            # Old ring-buffer events (seq <= last_seq) or duplicate sequence entries: never false gap!
                            self.duplicate_events_dropped += 1
                            continue
                        self.seen_sequences.add(seq_raw)
                        observed_new_seqs.add(seq_raw)

                        pair = ev.get('pair')
                        cat_obs = ev.get('category')
                        pol = ev.get('policy')
                        ev_type = ev.get('event_type')
                        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                            self._add_gap(step_i, ph, 'invalid_event_pair', f'recent_events[{idx_e}].pair={pair!r}')
                            continue
                        if (
                            not isinstance(cat_obs, str)
                            or not cat_obs.strip()
                            or not isinstance(pol, dict)
                            or not isinstance(ev_type, str)
                            or not ev_type.strip()
                        ):
                            self._add_gap(
                                step_i, ph, 'missing_event_metadata',
                                f'seq={seq_raw} missing category/policy/event_type',
                            )
                        if isinstance(ev_type, str) and 'LOST' in ev_type.upper():
                            continue
                        p0, p1 = (str(pair[0]), str(pair[1])) if str(pair[0]) <= str(pair[1]) else (str(pair[1]), str(pair[0]))
                        canon = (p0, p1)
                        if canon in step_ev_pairs_seen:
                            self.duplicate_events_dropped += 1
                            continue
                        step_ev_pairs_seen.add(canon)

                        audit_cat = self.classify_pair(p0, p1, phase=ph, policy=(pol if isinstance(pol, dict) else None))
                        self.unique_event_counts[audit_cat] = self.unique_event_counts.get(audit_cat, 0) + 1
                        # Transient = occurred during this step (new sequence) but already ended before step-end active_pairs!
                        is_transient = canon not in active_pair_set
                        if is_transient:
                            self.transient_event_counts[audit_cat] = self.transient_event_counts.get(audit_cat, 0) + 1
                            t_item = {
                                'sim_step': step_i,
                                'phase': ph,
                                'sequence': seq_raw,
                                'kind': 'transient_same_step',
                                'event_type': str(ev.get('event_type', '')),
                                'pair': [p0, p1],
                                'obs_category': cat_obs,
                                'policy_reason': pol.get('reason') if isinstance(pol, dict) else None,
                                'policy_shared_stop': bool(pol.get('shared_stop')) if isinstance(pol, dict) else None,
                                'audit_category': audit_cat,
                            }
                            step_transient.append(t_item)
                            if audit_cat.startswith('unexpected_'):
                                self.unexpected_events_detail.append(t_item)
                            elif audit_cat.startswith('unknown_'):
                                self._add_gap(step_i, ph, audit_cat, f'unclassified transient pair {[p0, p1]}')

                    observed_new_seqs_list = sorted(observed_new_seqs)
                    max_obs = max(observed_new_seqs) if observed_new_seqs else self.last_seq
                    if ev_seq_valid and max_obs > int(ev_seq_top):
                        self._add_gap(
                            step_i, ph, 'event_sequence_exceeds_snapshot_counter',
                            f'observed seq {max_obs} > snapshot event_sequence={ev_seq_top}',
                        )
                    target_top = max(max_obs, int(ev_seq_top)) if ev_seq_valid else max_obs
                    if target_top > self.last_seq:
                        expected_set = set(range(self.last_seq + 1, target_top + 1))
                        missing_seqs = sorted(expected_set - observed_new_seqs)
                        if missing_seqs:
                            preview = missing_seqs[:10]
                            suffix = f'... (+{len(missing_seqs) - 10} more)' if len(missing_seqs) > 10 else ''
                            code = (
                                'event_sequence_gap_overflow'
                                if (not observed_new_seqs or min(observed_new_seqs) > self.last_seq + 1)
                                else 'event_sequence_missing_entries'
                            )
                            self._add_gap(
                                step_i, ph, code,
                                f'expected continuous sequences {self.last_seq + 1}..{target_top}, missing {preview}{suffix}',
                            )
                        self.last_seq = max(self.last_seq, target_top)

        # 3) Optional explicit force / impulse records (strictly separated from contact reports, yet unexpected force STILL fails strict verdict!)
        if step_impulses is not None:
            if not isinstance(step_impulses, list):
                self._add_gap(
                    step_i, ph, 'invalid_force_container',
                    f'step_impulses must be list or None, got {type(step_impulses).__name__}',
                )
            else:
                self.force_records_provided_steps += 1
                for idx_f, f_item in enumerate(step_impulses):
                    if not isinstance(f_item, dict):
                        self._add_gap(step_i, ph, 'invalid_force_entry', f'step_impulses[{idx_f}] not dict')
                        continue
                    pair = f_item.get('pair')
                    raw_mag = f_item.get('impulse_norm_ns', f_item.get('force_norm_n'))
                    if (
                        not isinstance(pair, (list, tuple))
                        or len(pair) != 2
                        or isinstance(raw_mag, bool)
                        or not isinstance(raw_mag, (int, float))
                        or not math.isfinite(float(raw_mag))
                        or float(raw_mag) < 0.0
                    ):
                        self._add_gap(
                            step_i, ph, 'invalid_force_entry',
                            f'step_impulses[{idx_f}] invalid pair/magnitude: {f_item!r}',
                        )
                        continue
                    imp_norm = float(raw_mag)
                    if imp_norm > 0.0:
                        p0, p1 = (str(pair[0]), str(pair[1])) if str(pair[0]) <= str(pair[1]) else (str(pair[1]), str(pair[0]))
                        fcat = self.classify_pair(p0, p1, phase=ph, policy=None)
                        rec_f = {
                            'sim_step': step_i,
                            'phase': ph,
                            'pair': [p0, p1],
                            'magnitude': round(imp_norm, 6),
                            'unit': 'N*s' if 'impulse_norm_ns' in f_item else 'N',
                            'audit_category': fcat,
                        }
                        step_forces.append(rec_f)
                        self.nonzero_force_events.append(rec_f)
                        if fcat.startswith('unknown_'):
                            self._add_gap(step_i, ph, f'force_{fcat}', f'unclassified force pair {[p0, p1]}')

        step_row = {
            'sim_step': step_i,
            'phase': ph,
            'contact_safety_state': cs_state,
            'raw_event_sequence': raw_ev_seq_recorded,
            'raw_new_sequences': observed_new_seqs_list,
            'sustained_contacts': step_sustained,
            'transient_contacts': step_transient,
            'nonzero_force_records': (step_forces if isinstance(step_impulses, list) else None),
        }
        self.step_records.append(step_row)
        return step_row

    def summary(self) -> dict[str, Any]:
        unexp_sustained = {k: v for k, v in sorted(self.sustained_step_counts.items()) if k.startswith('unexpected_')}
        unexp_transient = {k: v for k, v in sorted(self.transient_event_counts.items()) if k.startswith('unexpected_')}
        unexp_force_items = [x for x in self.nonzero_force_events if x['audit_category'].startswith('unexpected_')]
        unexp_force_counts: dict[str, int] = {}
        for x in unexp_force_items:
            unexp_force_counts[x['audit_category']] = unexp_force_counts.get(x['audit_category'], 0) + 1

        any_unexpected_event = bool(unexp_sustained or unexp_transient)
        any_unexpected_force = bool(unexp_force_items)
        any_unexpected = bool(any_unexpected_event or any_unexpected_force)
        audit_complete = bool(self.steps_recorded > 0 and len(self.audit_gaps) == 0)

        if any_unexpected:
            strict_verdict = 'fail'
        elif not audit_complete:
            strict_verdict = 'unknown'
        else:
            strict_verdict = 'pass'

        if self.force_records_provided_steps == 0:
            force_status = 'not_recorded'
        elif self.force_records_provided_steps < self.steps_recorded:
            force_status = 'partially_recorded'
        else:
            force_status = 'recorded_all_steps'

        return {
            'steps_recorded': self.steps_recorded,
            'audit_complete': audit_complete,
            'audit_gap_count': len(self.audit_gaps),
            'audit_gaps': list(self.audit_gaps),
            'contact_safety_normal_all_steps': self.contact_safety_normal_all_steps,
            'contact_safety_non_normal_steps': list(self.contact_safety_non_normal_steps),
            'strict_zero_unexpected_contact': strict_verdict,
            'any_unexpected_contact_event_detected': any_unexpected_event,
            'any_unexpected_force_detected': any_unexpected_force,
            'any_unexpected_contact_detected': any_unexpected,
            'sustained_step_counts_by_category': dict(sorted(self.sustained_step_counts.items())),
            'transient_event_counts_by_category': dict(sorted(self.transient_event_counts.items())),
            'unique_event_counts_by_category': dict(sorted(self.unique_event_counts.items())),
            'unexpected_sustained_step_counts': unexp_sustained,
            'unexpected_transient_event_counts': unexp_transient,
            'duplicate_events_dropped': self.duplicate_events_dropped,
            'unexpected_events_detail': list(self.unexpected_events_detail),
            'force_telemetry_status': force_status,
            'force_records_provided_steps': self.force_records_provided_steps,
            'nonzero_force_event_count': (len(self.nonzero_force_events) if self.force_records_provided_steps > 0 else None),
            'nonzero_force_events': (list(self.nonzero_force_events) if self.force_records_provided_steps > 0 else None),
            'unexpected_nonzero_force_count': (len(unexp_force_items) if self.force_records_provided_steps > 0 else None),
            'unexpected_nonzero_force_counts_by_category': (
                dict(sorted(unexp_force_counts.items())) if self.force_records_provided_steps > 0 else None
            ),
        }


class StrictActivatedContactRecorder(StrictPhaseContactRecorder):
    """默认开启对象激活态严格区分的接触审计器（R3.6 正式入口）。

    未知激活状态的非目标场景物体触地绝不默认归类为安全停放，强制记为
    `unknown_activation_scene_ground_contact` 并使 `audit_complete=False`。
    """

    def __init__(
        self,
        *,
        target_prim_prefix: str,
        support_colliders: set[str] | tuple[str, ...] | list[str] = (),
        initial_event_sequence: int = 0,
        inactive_parked_prefixes: set[str] | tuple[str, ...] | list[str] | None = None,
        active_neighbor_prefixes: set[str] | tuple[str, ...] | list[str] | None = None,
        legal_support_prefixes: set[str] | tuple[str, ...] | list[str] = DEFAULT_LEGAL_SUPPORT_PREFIXES,
    ) -> None:
        super().__init__(
            target_prim_prefix=target_prim_prefix,
            support_colliders=support_colliders,
            initial_event_sequence=initial_event_sequence,
            inactive_parked_prefixes=inactive_parked_prefixes,
            active_neighbor_prefixes=active_neighbor_prefixes,
            legal_support_prefixes=legal_support_prefixes,
            strict_object_activation_audit=True,
        )


__all__ = [
    'DEFAULT_LEGAL_SUPPORT_PREFIXES',
    'PHASE_CONTACT_AUDITOR_ORIGIN',
    'PHASE_CONTACT_AUDITOR_VERSION',
    'VALID_EXECUTION_PHASES',
    'PhaseContactAuditor',
    'StrictActivatedContactRecorder',
    'StrictPhaseContactRecorder',
]
