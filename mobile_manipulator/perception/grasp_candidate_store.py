"""任务 3D.1：可复用统一抓取候选库（严格解耦“抓姿自身信息”与“不同底盘站位评价结果”）。

核心约束：
1. 绝不因当前底盘位置 IK 失败或路径规划失败而永久删除抓姿候选（供后续移动底盘站位优化复用）；
2. 明确区分以下状态：
   - `intrinsic_geom_infeasible`：抓姿自身几何不可行（如夹宽超 80 mm、掌部/指体自撞目标或零有效接触）；
   - `obs_uncertain`：当前观测不足、存在显著未知空间或目标点云缺失；
   - `base_ik_unreachable`：当前底盘站位下 IK 不可达（换站位可能可达）；
   - `base_path_blocked`：当前站位下接近/微抬/抽出路径受阻（换站位或绕障可能可达）；
   - `unplanned`：尚未送入精确规划器；
   - `planned_ok`：当前站位已通过完整轨迹规划与独立碰撞审计；
   - `physx_pass` / `physx_fail`：已执行真实 PhysX 物理验证的成败结果。
3. 抓姿自身信息（`candidates_intrinsic.jsonl`）与各底盘站位下的评价结果（`base_pose_evaluations.jsonl`）
   分文件独立落盘，同一 `candidate_id` 可挂接多个不同 `base_pose_key` 的评估记录。
4. 离线存在性探针（如手选马克杯杯沿探针）通过 `is_offline_probe=True` 严格隔离，绝不混入在线算法统计。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from mobile_manipulator.perception.task_frame import TaskFrame

VALID_INTRINSIC_STATUSES = (
    'feasible',
    'intrinsic_geom_infeasible',
    'obs_uncertain',
)

VALID_EVAL_STATUSES = (
    'intrinsic_geom_infeasible',
    'obs_uncertain',
    'base_ik_unreachable',
    'base_path_blocked',
    'unplanned',
    'planned_ok',
    'physx_pass',
    'physx_fail',
)


def make_base_pose_key(base_pose_w: tuple[float, float, float] | list[float]) -> str:
    bx, by, byaw = float(base_pose_w[0]), float(base_pose_w[1]), float(base_pose_w[2])
    return f'bp_x{bx:+.3f}_y{by:+.3f}_yaw{math.degrees(byaw):+.1f}deg'


@dataclass
class GraspCandidateIntrinsicRecord:
    """与底盘站位无关的抓取候选本体记录（永久保留，绝不因单站位 IK/规划失败删除）。"""
    candidate_id: str
    method: str
    method_version: str
    method_params: dict[str, Any]
    source_subbranch: str
    case_id: str
    scene_name: str
    n_views_used: int
    views_used: list[str]
    obs_base_pose_w: list[float]
    grasp_center_w: list[float]
    approach_dir_w: list[float]
    closing_dir_w: list[float]
    rotation_w_3x3: list[list[float]]
    grasp_center_task: list[float]
    approach_dir_task: list[float]
    closing_dir_task: list[float]
    raw_score: float | None
    raw_rank: int
    grasp_width_m: float
    pregrasp_opening_m: float
    tcp_offset_z_m: float
    grasp_depth_m: float | None
    pregrasp_backoff_m: float
    extract_clear_x_m: float
    gripper_convention: str
    allowed_flips: list[bool]
    intrinsic_status: str = 'feasible'
    intrinsic_reject_reasons: list[str] = field(default_factory=list)
    is_offline_probe: bool = False
    online_diagnostics: dict[str, Any] = field(default_factory=dict)
    offline_gt_diagnostics: dict[str, Any] = field(default_factory=dict)
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.intrinsic_status not in VALID_INTRINSIC_STATUSES:
            raise ValueError(f'Invalid intrinsic_status={self.intrinsic_status!r}')

    @classmethod
    def from_grasp_pose(
        cls,
        *,
        candidate_id: str,
        method: str,
        method_version: str,
        method_params: dict[str, Any],
        source_subbranch: str,
        case_id: str,
        scene_name: str,
        n_views_used: int,
        views_used: list[str],
        obs_base_pose_w: tuple[float, float, float] | list[float],
        grasp,
        raw_score: float | None,
        raw_rank: int,
        grasp_depth_m: float | None = None,
        gripper_convention: str = 'xarm_parallel_internal',
        allowed_flips: Iterable[bool] = (False, True),
        intrinsic_status: str = 'feasible',
        intrinsic_reject_reasons: Iterable[str] = (),
        is_offline_probe: bool = False,
        task_frame: TaskFrame | None = None,
        online_diagnostics: dict[str, Any] | None = None,
        offline_gt_diagnostics: dict[str, Any] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> 'GraspCandidateIntrinsicRecord':
        tf = task_frame if task_frame is not None else TaskFrame()
        gc_w = np.asarray(grasp.grasp_center_w, dtype=np.float64)
        app_w = np.asarray(grasp.approach_dir_w, dtype=np.float64)
        app_w = app_w / max(float(np.linalg.norm(app_w)), 1e-9)
        cls_w = np.asarray(grasp.closing_axis_w, dtype=np.float64)
        cls_w = cls_w - float(np.dot(cls_w, app_w)) * app_w
        cls_w = cls_w / max(float(np.linalg.norm(cls_w)), 1e-9)
        R_w = grasp.rotation_matrix(flip_180=False)

        gc_t = tf.world_to_task_points(gc_w.reshape(1, 3))[0]
        p0_t = tf.world_to_task_points(np.zeros((1, 3), dtype=np.float64))[0]
        app_t = tf.world_to_task_points(app_w.reshape(1, 3))[0] - p0_t
        app_t = app_t / max(float(np.linalg.norm(app_t)), 1e-9)
        cls_t = tf.world_to_task_points(cls_w.reshape(1, 3))[0] - p0_t
        cls_t = cls_t / max(float(np.linalg.norm(cls_t)), 1e-9)

        return cls(
            candidate_id=str(candidate_id),
            method=str(method),
            method_version=str(method_version),
            method_params=dict(method_params),
            source_subbranch=str(source_subbranch),
            case_id=str(case_id),
            scene_name=str(scene_name),
            n_views_used=int(n_views_used),
            views_used=[str(v) for v in views_used],
            obs_base_pose_w=[round(float(v), 5) for v in obs_base_pose_w],
            grasp_center_w=[round(float(v), 5) for v in gc_w],
            approach_dir_w=[round(float(v), 5) for v in app_w],
            closing_dir_w=[round(float(v), 5) for v in cls_w],
            rotation_w_3x3=[[round(float(x), 6) for x in row] for row in R_w],
            grasp_center_task=[round(float(v), 5) for v in gc_t],
            approach_dir_task=[round(float(v), 5) for v in app_t],
            closing_dir_task=[round(float(v), 5) for v in cls_t],
            raw_score=(round(float(raw_score), 5) if raw_score is not None else None),
            raw_rank=int(raw_rank),
            grasp_width_m=round(float(grasp.grasp_width_m), 5),
            pregrasp_opening_m=round(float(grasp.resolved_pregrasp_opening_m()), 5),
            tcp_offset_z_m=round(float(grasp.tcp_offset_z_m), 5),
            grasp_depth_m=(round(float(grasp_depth_m), 5) if grasp_depth_m is not None else None),
            pregrasp_backoff_m=round(float(grasp.pregrasp_backoff_m), 5),
            extract_clear_x_m=round(float(grasp.extract_clear_x_m), 4),
            gripper_convention=str(gripper_convention),
            allowed_flips=[bool(fl) for fl in allowed_flips],
            intrinsic_status=str(intrinsic_status),
            intrinsic_reject_reasons=[str(r) for r in intrinsic_reject_reasons],
            is_offline_probe=bool(is_offline_probe),
            online_diagnostics=dict(online_diagnostics or {}),
            offline_gt_diagnostics=dict(offline_gt_diagnostics or {}),
            extra_metadata=dict(extra_metadata or {}),
        )


@dataclass
class BasePoseEvaluationRecord:
    """特定底盘站位 (x, y, yaw) 下的运动学/规划/物理执行评价记录（与抓姿本体严格分离）。"""
    candidate_id: str
    base_pose_key: str
    base_pose_w: list[float]
    planner_name: str
    eval_status: str
    failure_stage: str = ''
    reject_reason: str = ''
    q_start: list[float] | None = None
    ik_feasible: bool | None = None
    ik_branch_count: int | None = None
    flipped_180: bool | None = None
    min_joint_margin_deg: float | None = None
    pregrasp_clearance_m: float | None = None
    approach_clearance_m: float | None = None
    extract_clearance_m: float | None = None
    held_object_checked: bool = False
    held_object_proxy_source: str = 'none_unchecked'
    plan_time_ms: float | None = None
    physx_executed: bool = False
    physx_outcome: str | None = None
    physx_details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.eval_status not in VALID_EVAL_STATUSES:
            raise ValueError(f'Invalid eval_status={self.eval_status!r}')


class GraspCandidateStore:
    """统一抓取候选库容器，支持多方法聚合、多底盘站位独立评估与 JSONL 持久化。"""

    SCHEMA_VERSION = 'grasp_candidate_store_v1'

    def __init__(self) -> None:
        self.candidates: dict[str, GraspCandidateIntrinsicRecord] = {}
        # key: (candidate_id, base_pose_key, planner_name)
        self.evaluations: dict[tuple[str, str, str], BasePoseEvaluationRecord] = {}

    def add_candidate(self, rec: GraspCandidateIntrinsicRecord) -> None:
        self.candidates[rec.candidate_id] = rec

    def add_evaluation(self, ev: BasePoseEvaluationRecord) -> None:
        if ev.candidate_id not in self.candidates:
            raise KeyError(f'Candidate {ev.candidate_id!r} must be added before adding its base-pose evaluation')
        key = (ev.candidate_id, ev.base_pose_key, ev.planner_name)
        self.evaluations[key] = ev

    def get_evaluations_for_candidate(self, candidate_id: str) -> list[BasePoseEvaluationRecord]:
        return [ev for (cid, _, _), ev in self.evaluations.items() if cid == candidate_id]

    def query_candidates(
        self,
        *,
        case_id: str | None = None,
        n_views_used: int | None = None,
        method: str | None = None,
        intrinsic_status: str | None = None,
        eval_status: str | None = None,
        planner_name: str | None = None,
        base_pose_key: str | None = None,
        min_raw_score: float | None = None,
        exclude_offline_probes: bool = True,
    ) -> list[GraspCandidateIntrinsicRecord]:
        out: list[GraspCandidateIntrinsicRecord] = []
        for cid, rec in self.candidates.items():
            if exclude_offline_probes and rec.is_offline_probe:
                continue
            if case_id is not None and rec.case_id != case_id:
                continue
            if n_views_used is not None and rec.n_views_used != int(n_views_used):
                continue
            if method is not None and rec.method != method:
                continue
            if intrinsic_status is not None and rec.intrinsic_status != intrinsic_status:
                continue
            if min_raw_score is not None and (rec.raw_score is None or rec.raw_score < float(min_raw_score)):
                continue
            if eval_status is not None:
                evs = self.get_evaluations_for_candidate(cid)
                matched = False
                for ev in evs:
                    if planner_name is not None and ev.planner_name != planner_name:
                        continue
                    if base_pose_key is not None and ev.base_pose_key != base_pose_key:
                        continue
                    if ev.eval_status == eval_status:
                        matched = True
                        break
                if not matched:
                    continue
            out.append(rec)
        return out

    def summary_by_method(self, *, exclude_offline_probes: bool = False) -> dict[str, dict[str, Any]]:
        by_m: dict[str, dict[str, Any]] = {}
        for cid, rec in self.candidates.items():
            if exclude_offline_probes and rec.is_offline_probe:
                continue
            st = by_m.setdefault(
                rec.method,
                dict(
                    total_candidates=0,
                    is_offline_probe=bool(rec.is_offline_probe),
                    intrinsic_counts={k: 0 for k in VALID_INTRINSIC_STATUSES},
                    eval_counts_by_planner={},
                    cases_covered=[],
                ),
            )
            st['total_candidates'] += 1
            st['intrinsic_counts'][rec.intrinsic_status] = st['intrinsic_counts'].get(rec.intrinsic_status, 0) + 1
            if rec.case_id not in st['cases_covered']:
                st['cases_covered'].append(rec.case_id)
            for ev in self.get_evaluations_for_candidate(cid):
                pmap = st['eval_counts_by_planner'].setdefault(ev.planner_name, {k: 0 for k in VALID_EVAL_STATUSES})
                pmap[ev.eval_status] = pmap.get(ev.eval_status, 0) + 1
        for st in by_m.values():
            st['n_cases_covered'] = len(st['cases_covered'])
            st['cases_covered'] = sorted(st['cases_covered'])
        return by_m

    def save(self, store_dir: str | Path) -> Path:
        sdir = Path(store_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        cand_path = sdir / 'candidates_intrinsic.jsonl'
        eval_path = sdir / 'base_pose_evaluations.jsonl'
        man_path = sdir / 'manifest.json'

        with cand_path.open('w', encoding='utf-8') as f:
            for rec in self.candidates.values():
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + '\n')

        with eval_path.open('w', encoding='utf-8') as f:
            for ev in self.evaluations.values():
                f.write(json.dumps(asdict(ev), ensure_ascii=False) + '\n')

        manifest = dict(
            schema_version=self.SCHEMA_VERSION,
            n_candidates=len(self.candidates),
            n_evaluations=len(self.evaluations),
            files=dict(
                candidates_intrinsic=cand_path.name,
                base_pose_evaluations=eval_path.name,
            ),
            summary_by_method=self.summary_by_method(exclude_offline_probes=False),
        )
        man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
        return sdir

    @classmethod
    def load(cls, store_dir: str | Path) -> 'GraspCandidateStore':
        sdir = Path(store_dir)
        store = cls()
        cand_path = sdir / 'candidates_intrinsic.jsonl'
        eval_path = sdir / 'base_pose_evaluations.jsonl'
        if cand_path.exists():
            with cand_path.open('r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        store.add_candidate(GraspCandidateIntrinsicRecord(**json.loads(line)))
        if eval_path.exists():
            with eval_path.open('r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        store.add_evaluation(BasePoseEvaluationRecord(**json.loads(line)))
        return store
