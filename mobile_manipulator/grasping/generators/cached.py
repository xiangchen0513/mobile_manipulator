"""只读历史候选缓存加载器（严格区分于实时网络推理，绝不冒充在线模型前向）。

支持直接回放历史归档的原始候选 JSON（如 `exp06_batch3/edgegrasp/edgegrasp_std_raw_proposals.json`、
`vn_edgegrasp_raw_proposals.json`、`graspgenx_moe_raw_proposals.json`），所有返回的候选均显式写入
`metadata['source_kind'] = 'cached_readonly_replay'` 并记录缓存文件路径。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from mobile_manipulator.contracts.gripper_geometry import DEFAULT_TCP_OFFSET_Z_M
from mobile_manipulator.grasping.interface import (
    GraspCandidateProposal,
    GraspObservationInput,
)
from mobile_manipulator.modules.spec import ModuleConfigError


def _strict_pos_int(val: Any, name: str) -> int:
    if type(val) is not int or val <= 0:
        raise ModuleConfigError(f'{name} must be a positive int (not bool), got {val!r}')
    return val


def _check_base_pose_close(
    a: Sequence[float],
    b: Sequence[float],
    *,
    pos_tol_m: float = 1e-3,
    yaw_tol_rad: float = 1e-3,
) -> tuple[bool, float, float]:
    if len(a) != 3 or len(b) != 3:
        return False, float('inf'), float('inf')
    da = [float(x) for x in a]
    db = [float(x) for x in b]
    if not all(math.isfinite(x) for x in da + db):
        return False, float('inf'), float('inf')
    dpos = math.hypot(da[0] - db[0], da[1] - db[1])
    dyaw = abs(math.atan2(math.sin(da[2] - db[2]), math.cos(da[2] - db[2])))
    return (dpos <= pos_tol_m and dyaw <= yaw_tol_rad), dpos, dyaw


class CachedProposalsGenerator:
    """只读历史候选缓存生成器（仅用于离线对照回放，严禁当作实时推理结果）。

    严格校验：
    - 拒绝缺失 `case_id` / `n_views` 的畸形缓存项，拒绝重复歧义条目（`len(matches) > 1`）；
    - 核对 `expected_method`、`expected_views`（若缓存记录含视角名列表）、`expected_base_pose_w`
      （及 `obs.base_pose_w`）、候选 `frame_id == 'world'` 与 `units == 'm'`；
    - 历史缓存缺少视角顺序等可选字段时保留只读兼容，并在 `last_entry_meta['unverifiable_fields']`
      显式声明哪些字段无法从旧缓存核实。
    """

    name = 'cached_proposals_readonly'

    def __init__(
        self,
        *,
        cache_path: str | Path,
        case_id: str,
        n_views: int = 2,
        expected_method: str | None = None,
        expected_views: Sequence[str] | None = None,
        expected_base_pose_w: Sequence[float] | None = None,
        expected_frame_id: str = 'world',
        expected_units: str = 'm',
        source_method_override: str | None = None,
        branch_filter: str | None = None,
        max_proposals: int | None = None,
    ):
        self.cache_path = Path(cache_path).expanduser().resolve()
        if not self.cache_path.exists():
            raise FileNotFoundError(f'Cached proposal JSON not found: {self.cache_path}')
        if not isinstance(case_id, str) or not case_id.strip():
            raise ModuleConfigError(f'case_id must be a non-empty string, got {case_id!r}')
        self.case_id = case_id.strip()
        self.n_views = _strict_pos_int(n_views, 'n_views')
        if expected_method is not None and (not isinstance(expected_method, str) or not expected_method.strip()):
            raise ModuleConfigError(f'expected_method must be a non-empty string or None, got {expected_method!r}')
        self.expected_method = expected_method.strip() if expected_method is not None else None
        self.expected_views = tuple(str(v) for v in expected_views) if expected_views is not None else None
        if expected_base_pose_w is not None:
            bp = tuple(float(v) for v in expected_base_pose_w)
            if len(bp) != 3 or not all(math.isfinite(x) for x in bp):
                raise ModuleConfigError(f'expected_base_pose_w must be 3 finite numbers, got {expected_base_pose_w!r}')
            self.expected_base_pose_w: tuple[float, float, float] | None = bp
        else:
            self.expected_base_pose_w = None
        self.expected_frame_id = str(expected_frame_id)
        self.expected_units = str(expected_units)
        self.source_method_override = source_method_override
        self.branch_filter = branch_filter
        self.max_proposals = _strict_pos_int(max_proposals, 'max_proposals') if max_proposals is not None else None
        self.last_entry_meta: dict[str, Any] = {}

    def _load_matching_entry(self) -> dict[str, Any]:
        payload = json.loads(self.cache_path.read_text(encoding='utf-8'))
        if isinstance(payload, dict):
            rows = [payload]
        elif isinstance(payload, list):
            rows = payload
        else:
            raise ModuleConfigError(f'Unsupported cached proposal JSON root type: {type(payload).__name__}')

        matches: list[dict[str, Any]] = []
        for idx, r in enumerate(rows):
            if not isinstance(r, dict):
                raise ModuleConfigError(f'Cached proposal entry #{idx} in {self.cache_path} is not a dict')
            r_case = r.get('case_id')
            r_nv = r.get('n_views')
            if not isinstance(r_case, str) or not r_case.strip():
                raise ModuleConfigError(f'Cached proposal entry #{idx} in {self.cache_path} is missing valid case_id')
            if type(r_nv) is not int or r_nv <= 0:
                raise ModuleConfigError(
                    f'Cached proposal entry #{idx} (case_id={r_case!r}) in {self.cache_path} '
                    f'has missing or invalid n_views={r_nv!r}'
                )
            if r_case == self.case_id and r_nv == self.n_views:
                if self.expected_method is not None:
                    entry_m = r.get('method')
                    if entry_m == self.expected_method:
                        matches.append(r)
                else:
                    matches.append(r)

        if not matches:
            avail = [(r.get('case_id'), r.get('n_views'), r.get('method')) for r in rows[:10] if isinstance(r, dict)]
            raise ModuleConfigError(
                f'No cached proposal entry for case_id={self.case_id!r}, n_views={self.n_views}'
                + (f', expected_method={self.expected_method!r}' if self.expected_method is not None else '')
                + f' in {self.cache_path}. Sample entries: {avail}'
            )
        if len(matches) > 1:
            methods_found = [m.get('method') for m in matches]
            raise ModuleConfigError(
                f'Ambiguous duplicate cached proposal entries ({len(matches)} matches) for '
                f'case_id={self.case_id!r}, n_views={self.n_views} in {self.cache_path} '
                f'(methods={methods_found}). Disambiguate cache file or specify expected_method.'
            )
        return matches[0]

    def generate(self, obs: GraspObservationInput | None = None) -> list[GraspCandidateProposal]:
        entry = self._load_matching_entry()
        entry_method = entry.get('method')
        if self.expected_method is not None and entry_method != self.expected_method:
            raise ModuleConfigError(
                f'Cached proposal method mismatch in {self.cache_path}: '
                f'expected {self.expected_method!r}, got {entry_method!r}.'
            )

        verified_fields: list[str] = ['case_id', 'n_views']
        unverifiable_fields: list[str] = []
        if entry_method is not None:
            verified_fields.append('method')
        else:
            unverifiable_fields.append('entry_method_missing')

        # 1) Base pose check against expected_base_pose_w and obs.base_pose_w
        entry_bp = entry.get('base_pose_w')
        ref_bp: Sequence[float] | None = self.expected_base_pose_w
        if ref_bp is None and obs is not None:
            ref_bp = obs.base_pose_w
        elif ref_bp is not None and obs is not None:
            ok_pair, dpos_o, dyaw_o = _check_base_pose_close(ref_bp, obs.base_pose_w)
            if not ok_pair:
                raise ModuleConfigError(
                    f'expected_base_pose_w={list(ref_bp)} conflicts with obs.base_pose_w={list(obs.base_pose_w)} '
                    f'(dpos={dpos_o:.4f} m, dyaw={dyaw_o:.4f} rad).'
                )

        if entry_bp is not None:
            if ref_bp is not None:
                ok_bp, dpos, dyaw = _check_base_pose_close(entry_bp, ref_bp)
                if not ok_bp:
                    raise ModuleConfigError(
                        f'Cached entry base_pose_w={entry_bp} mismatches observation base_pose_w={list(ref_bp)} '
                        f'for case_id={self.case_id!r}, n_views={self.n_views} '
                        f'(dpos={dpos:.4f} m, dyaw={dyaw:.4f} rad).'
                    )
                verified_fields.append('base_pose_w')
            else:
                unverifiable_fields.append('base_pose_w_no_reference_obs')
        else:
            unverifiable_fields.append('base_pose_w_absent_in_legacy_cache')

        # 2) View order / view names check (if recorded in cache; legacy exp06 caches lack view_names)
        entry_views = entry.get('view_names') if 'view_names' in entry else entry.get('views_used')
        if entry_views is not None:
            ev_tuple = tuple(str(v) for v in entry_views)
            if len(ev_tuple) != self.n_views:
                raise ModuleConfigError(
                    f'Cached entry view_names length ({len(ev_tuple)}) != n_views ({self.n_views}) in {self.cache_path}.'
                )
            if self.expected_views is not None and ev_tuple != self.expected_views:
                raise ModuleConfigError(
                    f'Cached entry view order {list(ev_tuple)} mismatches observation views {list(self.expected_views)} '
                    f'for case_id={self.case_id!r}.'
                )
            verified_fields.append('view_names_order')
        else:
            unverifiable_fields.append('view_names_order_absent_in_legacy_cache')

        # 3) Entry-level frame/unit checks if present
        if 'frame_id' in entry:
            if str(entry['frame_id']) != self.expected_frame_id:
                raise ModuleConfigError(
                    f'Cached entry frame_id={entry["frame_id"]!r} != expected {self.expected_frame_id!r}.'
                )
            verified_fields.append('entry_frame_id')
        else:
            unverifiable_fields.append('entry_level_frame_id_inferred_from_proposal_schema')

        if 'units' in entry:
            if str(entry['units']) != self.expected_units:
                raise ModuleConfigError(
                    f'Cached entry units={entry["units"]!r} != expected {self.expected_units!r}.'
                )
            verified_fields.append('entry_units')
        else:
            unverifiable_fields.append('entry_level_units_inferred_from_proposal_schema')

        method_name = str(self.source_method_override or entry_method or 'cached_unknown')
        raw_list = entry.get('proposals', [])
        if not isinstance(raw_list, list):
            raise ModuleConfigError(f'Cached entry proposals must be a list in {self.cache_path}')

        proposals: list[GraspCandidateProposal] = []
        for idx, p in enumerate(raw_list):
            if self.branch_filter is not None and p.get('source_subbranch') != self.branch_filter:
                continue

            if 'edge_pose_origin_w' in p:
                prop_frame = str(p.get('frame_id', 'world'))
                prop_units = str(p.get('units', 'm'))
                if prop_frame != self.expected_frame_id or prop_units != self.expected_units:
                    raise ModuleConfigError(
                        f'Proposal #{idx} frame/units mismatch: ({prop_frame!r}, {prop_units!r}) '
                        f'!= expected ({self.expected_frame_id!r}, {self.expected_units!r}).'
                    )
                prop = GraspCandidateProposal(
                    candidate_id=str(p['candidate_id']),
                    source_method=method_name,
                    grasp_center=tuple(float(v) for v in p['edge_pose_origin_w']),
                    approach_dir=tuple(float(v) for v in p['edge_approach_dir_w']),
                    closing_dir=tuple(float(v) for v in p['edge_closing_dir_w']),
                    predicted_width_m=float(p['predicted_width_m']),
                    frame_id=prop_frame,
                    units=prop_units,
                    raw_quality_score=float(p['raw_score']),
                    gripper_convention='edgegrasp_panda',
                    metadata=dict(
                        raw_rank=int(p.get('raw_rank', idx + 1)),
                        raw_logit=float(p.get('raw_logit', 0.0)),
                        source_kind='cached_readonly_replay',
                        cache_path=str(self.cache_path),
                    ),
                )
            elif 'ggx_flange_origin_w' in p:
                prop_frame = str(p.get('frame_id', 'world'))
                prop_units = str(p.get('units', 'm'))
                if prop_frame != self.expected_frame_id or prop_units != self.expected_units:
                    raise ModuleConfigError(
                        f'Proposal #{idx} frame/units mismatch: ({prop_frame!r}, {prop_units!r}) '
                        f'!= expected ({self.expected_frame_id!r}, {self.expected_units!r}).'
                    )
                prop = GraspCandidateProposal(
                    candidate_id=str(p['candidate_id']),
                    source_method=method_name,
                    grasp_center=tuple(float(v) for v in p['ggx_flange_origin_w']),
                    approach_dir=tuple(float(v) for v in p['ggx_approach_dir_w']),
                    closing_dir=tuple(float(v) for v in p['ggx_closing_dir_w']),
                    predicted_width_m=float(p['predicted_width_m']),
                    frame_id=prop_frame,
                    units=prop_units,
                    raw_quality_score=float(p['raw_score']),
                    grasp_depth_m=DEFAULT_TCP_OFFSET_Z_M,
                    tcp_offset_z_m=DEFAULT_TCP_OFFSET_Z_M,
                    gripper_convention='graspgenx_xarm_parallel',
                    metadata=dict(
                        raw_rank=int(p.get('raw_rank', idx + 1)),
                        source_subbranch=str(p.get('source_subbranch', 'unknown')),
                        online_cavity_target_points=int(p.get('online_cavity_target_points', 0)),
                        source_kind='cached_readonly_replay',
                        cache_path=str(self.cache_path),
                    ),
                )
            elif 'grasp_center' in p and 'approach_dir' in p and 'closing_dir' in p:
                prop_frame = str(p.get('frame_id', 'world'))
                prop_units = str(p.get('units', 'm'))
                if prop_frame != self.expected_frame_id or prop_units != self.expected_units:
                    raise ModuleConfigError(
                        f'Proposal #{idx} frame/units mismatch: ({prop_frame!r}, {prop_units!r}) '
                        f'!= expected ({self.expected_frame_id!r}, {self.expected_units!r}).'
                    )
                md = dict(p.get('metadata', {}))
                md['source_kind'] = 'cached_readonly_replay'
                md['cache_path'] = str(self.cache_path)
                prop = GraspCandidateProposal(
                    candidate_id=str(p['candidate_id']),
                    source_method=str(p.get('source_method', method_name)),
                    grasp_center=tuple(float(v) for v in p['grasp_center']),
                    approach_dir=tuple(float(v) for v in p['approach_dir']),
                    closing_dir=tuple(float(v) for v in p['closing_dir']),
                    predicted_width_m=float(p['predicted_width_m']),
                    frame_id=prop_frame,
                    units=prop_units,
                    raw_quality_score=(float(p['raw_quality_score']) if p.get('raw_quality_score') is not None else None),
                    grasp_depth_m=(float(p['grasp_depth_m']) if p.get('grasp_depth_m') is not None else None),
                    gripper_convention=str(p.get('gripper_convention', 'platform_xarm_parallel')),
                    pregrasp_opening_m=(float(p['pregrasp_opening_m']) if p.get('pregrasp_opening_m') is not None else None),
                    tcp_offset_z_m=(float(p['tcp_offset_z_m']) if p.get('tcp_offset_z_m') is not None else None),
                    extract_clear_x_m=(float(p['extract_clear_x_m']) if p.get('extract_clear_x_m') is not None else None),
                    metadata=md,
                )
            else:
                raise ModuleConfigError(
                    f'Unrecognized proposal schema in {self.cache_path}: keys={sorted(p.keys())}'
                )
            proposals.append(prop)
            if self.max_proposals is not None and len(proposals) >= self.max_proposals:
                break

        self.last_entry_meta = dict(
            source_kind='cached_readonly_replay',
            cache_path=str(self.cache_path),
            case_id=self.case_id,
            n_views=self.n_views,
            entry_method=entry_method,
            method=method_name,
            version=entry.get('version'),
            base_pose_w=entry_bp,
            view_names=(list(entry_views) if entry_views is not None else None),
            verified_fields=verified_fields,
            unverifiable_fields=unverifiable_fields,
            n_raw_entries=len(raw_list),
            n_returned=len(proposals),
        )
        return proposals
