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


def make_base_pose_key(
    base_pose_w: tuple[float, float, float] | list[float],
    *,
    precision: str = 'mm_0p1deg',
) -> str:
    """构造底盘站位键。

    - `precision='mm_0p1deg'`（默认，向后兼容既有候选库）：x/y 舍入至 1 mm，yaw 舍入至 0.1 deg；
      注意若两个近邻站位相差 <0.5 mm 或 <0.05 deg 会映射到同一键，`add_evaluation` 会显式报错拦截静默合并；
    - `precision='exact'`：保留微米与 0.0001 deg 精度，用于精细近邻站位评估。
    """
    bx, by, byaw = float(base_pose_w[0]), float(base_pose_w[1]), float(base_pose_w[2])
    deg = math.degrees(byaw)
    if precision == 'mm_0p1deg':
        return f'bp_x{bx:+.3f}_y{by:+.3f}_yaw{deg:+.1f}deg'
    if precision == 'exact':
        return f'bp_exact_x{bx:+.6f}_y{by:+.6f}_yaw{deg:+.4f}deg'
    raise ValueError(f'Unsupported base pose key precision={precision!r}; expected "mm_0p1deg" or "exact".')


def make_global_candidate_id(
    case_id: str,
    n_views_used: int,
    method: str,
    local_candidate_id: str,
    *,
    variant_tag: str | None = None,
    obs_identity: str | None = None,
) -> str:
    """构造跨场景、跨视角数、跨方法（及可选观测身份/变体版本）全局唯一的候选 ID。

    向后兼容：未传 `obs_identity` 时与历史 ID 格式完全一致；当同一 case / 视角数 / 方法
    来自不同采集批次或不同观测视角集合时，可显式传入 `obs_identity`（如 `source_capture_run_id`
    或观测摘要）消除歧义，避免与历史 ID 冲突。
    """
    base = f'{str(case_id)}__{int(n_views_used)}v__{str(method)}__{str(local_candidate_id)}'
    if obs_identity is not None and str(obs_identity).strip():
        base = f'{base}__obs_{str(obs_identity).strip()}'
    if variant_tag is not None and str(variant_tag).strip():
        return f'{base}__v_{str(variant_tag).strip()}'
    return base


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
    branch_id: str | None = None

    def __post_init__(self) -> None:
        if self.eval_status not in VALID_EVAL_STATUSES:
            raise ValueError(f'Invalid eval_status={self.eval_status!r}')


class GraspCandidateStore:
    """统一抓取候选库容器，支持多方法聚合、多底盘站位/多分支/双翻转独立评估与 JSONL 持久化。

    一致性保障：
    1. 禁止不同场景、不同方法或不同几何抓姿复用同一 `candidate_id` 静默覆盖旧本体（杜绝串写历史执行标签）；
    2. 禁止两个实际坐标不同的近邻底盘站位因 `base_pose_key` 舍入碰撞而静默合并覆盖；
    3. 同一 `(candidate_id, base_pose_key, planner_name)` 下按 `(branch_id, flipped_180)` 独立保存不同 IK 分支与翻转；
    4. 同一五元组重复评价时，`evaluations` 保存最新一条，同时完整历史按序保存在 `evaluation_history`（且可持久化往返），
       禁止未经显式允许用非物理评价覆写既有 `physx_pass`/`physx_fail` 标签。
    """

    SCHEMA_VERSION = 'grasp_candidate_store_v1'

    def __init__(self) -> None:
        self.candidates: dict[str, GraspCandidateIntrinsicRecord] = {}
        # key: (candidate_id, base_pose_key, planner_name, branch_id, flipped_180)
        self.evaluations: dict[tuple[str, str, str, str | None, bool | None], BasePoseEvaluationRecord] = {}
        self.evaluation_history: list[BasePoseEvaluationRecord] = []

    @staticmethod
    def _intrinsic_identity_fields(rec: GraspCandidateIntrinsicRecord) -> dict[str, Any]:
        return {
            'case_id': str(rec.case_id),
            'scene_name': str(rec.scene_name),
            'method': str(rec.method),
            'source_subbranch': str(rec.source_subbranch),
            'is_offline_probe': bool(rec.is_offline_probe),
            'n_views_used': int(rec.n_views_used),
            'views_used': tuple(str(v) for v in rec.views_used),
            'obs_base_pose_w': tuple(round(float(v), 5) for v in rec.obs_base_pose_w),
            'grasp_center_w': tuple(round(float(v), 5) for v in rec.grasp_center_w),
            'approach_dir_w': tuple(round(float(v), 5) for v in rec.approach_dir_w),
            'closing_dir_w': tuple(round(float(v), 5) for v in rec.closing_dir_w),
            'grasp_width_m': round(float(rec.grasp_width_m), 5),
            'pregrasp_opening_m': round(float(rec.pregrasp_opening_m), 5),
            'tcp_offset_z_m': round(float(rec.tcp_offset_z_m), 5),
            'pregrasp_backoff_m': round(float(rec.pregrasp_backoff_m), 5),
            'extract_clear_x_m': round(float(rec.extract_clear_x_m), 4),
            'gripper_convention': str(rec.gripper_convention),
            'allowed_flips': tuple(sorted({bool(x) for x in rec.allowed_flips})),
        }

    @classmethod
    def _intrinsic_identity(cls, rec: GraspCandidateIntrinsicRecord) -> tuple[Any, ...]:
        return tuple(cls._intrinsic_identity_fields(rec).items())

    def add_candidate(self, rec: GraspCandidateIntrinsicRecord) -> None:
        existing = self.candidates.get(rec.candidate_id)
        if existing is not None:
            old_f = self._intrinsic_identity_fields(existing)
            new_f = self._intrinsic_identity_fields(rec)
            diff_keys = [k for k in old_f if old_f[k] != new_f[k]]
            if diff_keys:
                diff_preview = {k: {'existing': old_f[k], 'new': new_f[k]} for k in diff_keys}
                raise ValueError(
                    f'Candidate ID collision / identity mutation for {rec.candidate_id!r} on fields '
                    f'{diff_keys}: {diff_preview}. Refusing to overwrite existing intrinsic record '
                    '(would hijack probe/opening/flip/observation provenance or historical physx labels). '
                    'Assign a distinct candidate_id via make_global_candidate_id(..., variant_tag=...).'
                )
        self.candidates[rec.candidate_id] = rec

    def add_evaluation(
        self,
        ev: BasePoseEvaluationRecord,
        *,
        allow_overwrite_physx: bool = False,
    ) -> None:
        if ev.candidate_id not in self.candidates:
            raise KeyError(f'Candidate {ev.candidate_id!r} must be added before adding its base-pose evaluation')

        rec = self.candidates[ev.candidate_id]
        if (
            ev.eval_status in ('planned_ok', 'physx_pass', 'physx_fail')
            and ev.flipped_180 is not None
            and rec.allowed_flips
            and bool(ev.flipped_180) not in {bool(x) for x in rec.allowed_flips}
        ):
            raise ValueError(
                f'Evaluation flipped_180={ev.flipped_180!r} is disallowed by candidate {ev.candidate_id!r} '
                f'allowed_flips={rec.allowed_flips!r} for eval_status={ev.eval_status!r}.'
            )

        # Detect near-neighbor base_pose_key rounding collisions across all existing evaluations for this candidate
        for existing in self.get_evaluations_for_candidate(ev.candidate_id):
            if existing.base_pose_key == ev.base_pose_key:
                a, b = existing.base_pose_w, ev.base_pose_w
                dpos = math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))
                dyaw = abs(math.atan2(math.sin(float(a[2]) - float(b[2])), math.cos(float(a[2]) - float(b[2]))))
                if dpos > 1e-5 or dyaw > 1e-5:
                    raise ValueError(
                        f'Base pose key rounding collision for candidate {ev.candidate_id!r}, key={ev.base_pose_key!r}: '
                        f'existing base_pose_w={a} vs new base_pose_w={b} (dpos={dpos*1000:.4f} mm, dyaw={math.degrees(dyaw):.4f} deg). '
                        'Use make_base_pose_key(..., precision="exact") to preserve distinct near-neighbor poses.'
                    )

        key = (ev.candidate_id, ev.base_pose_key, ev.planner_name, ev.branch_id, ev.flipped_180)
        prev = self.evaluations.get(key)
        if prev is not None and prev.eval_status in ('physx_pass', 'physx_fail') and not ev.physx_executed and not allow_overwrite_physx:
            raise ValueError(
                f'Refusing to overwrite recorded PhysX result ({prev.eval_status!r}) with non-PhysX evaluation '
                f'({ev.eval_status!r}) for key={key!r}. Pass allow_overwrite_physx=True if intentional.'
            )
        self.evaluations[key] = ev
        self.evaluation_history.append(ev)

    def get_evaluations_for_candidate(self, candidate_id: str) -> list[BasePoseEvaluationRecord]:
        return [ev for key, ev in self.evaluations.items() if key[0] == candidate_id]

    def get_evaluation_history_for_candidate(self, candidate_id: str) -> list[BasePoseEvaluationRecord]:
        return [ev for ev in self.evaluation_history if ev.candidate_id == candidate_id]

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
            if eval_status is not None or planner_name is not None or base_pose_key is not None:
                evs = self.get_evaluations_for_candidate(cid)
                matched = False
                for ev in evs:
                    if eval_status is not None and ev.eval_status != eval_status:
                        continue
                    if planner_name is not None and ev.planner_name != planner_name:
                        continue
                    if base_pose_key is not None and ev.base_pose_key != base_pose_key:
                        continue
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
        hist_path = sdir / 'evaluation_history.jsonl'
        man_path = sdir / 'manifest.json'

        with cand_path.open('w', encoding='utf-8') as f:
            for rec in self.candidates.values():
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + '\n')

        with eval_path.open('w', encoding='utf-8') as f:
            for ev in self.evaluations.values():
                f.write(json.dumps(asdict(ev), ensure_ascii=False) + '\n')

        with hist_path.open('w', encoding='utf-8') as f:
            for ev in self.evaluation_history:
                f.write(json.dumps(asdict(ev), ensure_ascii=False) + '\n')

        manifest = dict(
            schema_version=self.SCHEMA_VERSION,
            n_candidates=len(self.candidates),
            n_evaluations=len(self.evaluations),
            n_evaluation_history=len(self.evaluation_history),
            files=dict(
                candidates_intrinsic=cand_path.name,
                base_pose_evaluations=eval_path.name,
                evaluation_history=hist_path.name,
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
        hist_path = sdir / 'evaluation_history.jsonl'
        if cand_path.exists():
            with cand_path.open('r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        store.add_candidate(GraspCandidateIntrinsicRecord(**json.loads(line)))
        if hist_path.exists():
            with hist_path.open('r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        store.add_evaluation(BasePoseEvaluationRecord(**json.loads(line)), allow_overwrite_physx=True)
        elif eval_path.exists():
            with eval_path.open('r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        store.add_evaluation(BasePoseEvaluationRecord(**json.loads(line)), allow_overwrite_physx=True)
        return store
