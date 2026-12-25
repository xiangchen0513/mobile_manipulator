"""配置驱动的模块化切换运行入口（支持 segmentation / grasp_generation / ik / full_plan 四种模式）。

设计原则：
1. 严格配置校验：未知字段、非法方法 ID、缺依赖/缺权重、或非法规划器+IK 覆盖立即报错，严禁静默回退；
2. 透明溯源：每次运行结果均返回 `resolved_config` 与 `actual_backends`（真实后端类、规范源码路径、
   Python 解释器、第三方源码/权重路径与是否属于只读缓存）；
3. 严守在线/离线隔离：在线运行路径仅调用 `perception.online_replay.load_online_observation_case`，
   严禁读取 `offline_gt_meta.json` / `offline_gt.npz`。
"""
from __future__ import annotations

import copy
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from mobile_manipulator.config.yaml_loader import (
    ConfigurationError,
    load_strict_mapping_file,
    load_strict_yaml_text,
)
from mobile_manipulator.contracts.grasp_types import GraspPose6D
from mobile_manipulator.contracts.online_geometry import EstimatedObjectSpec
from mobile_manipulator.grasping.generators import create_grasp_generator
from mobile_manipulator.grasping.interface import (
    GripperFrameAdapter,
    build_online_held_proxy_from_points,
    check_adapted_grasp_online_collisions,
    evaluate_proposals_four_stages,
)
from mobile_manipulator.kinematics.ik import IKPoseRequest, create_ik_solver
from mobile_manipulator.kinematics.reachability import create_reachability_prior
from mobile_manipulator.modules.spec import (
    ModuleConfigError,
    UnsupportedCombinationError,
)
from mobile_manipulator.perception.online_replay import (
    build_fusion_and_obs_from_replay,
    load_online_observation_case,
)
from mobile_manipulator.perception.segmentation import create_segmenter
from mobile_manipulator.planning.grasp_planners import create_grasp_planner
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

DEFAULT_OBS_REPLAY_DIR = (
    MOBILE_MANIPULATOR_ROOT / 'generated' / 'experiments' / 'exp04_batch1_diag' / 'obs_replay_v1'
)

_ALLOWED_MODES = ('segmentation', 'grasp_generation', 'ik', 'full_plan')

_ALLOWED_TOP_KEYS: dict[str, set[str]] = {
    'segmentation': {'mode', 'obs_replay_dir', 'case_id', 'case_dir', 'view_index', 'segmentation'},
    'grasp_generation': {
        'mode', 'obs_replay_dir', 'case_id', 'case_dir', 'n_views', 'allow_fewer_views',
        'reachability', 'grasp_generation', 'grasp_planning',
        'evaluate_four_stages', 'k_plan_budget', 'rm4d_min_threshold',
        'include_proposals',
    },
    'ik': {'mode', 'endpoints_fixture', 'max_endpoints', 'verify_only', 'ik'},
    'full_plan': {
        'mode', 'obs_replay_dir', 'case_id', 'case_dir', 'n_views', 'allow_fewer_views',
        'plan_case_fixture', 'case_tag', 'candidate_index', 'allowed_flips',
        'grasp_generation', 'grasp_planning',
    },
}


def _strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise ModuleConfigError(
            f'{name} must be a strict boolean True/False (not string "false" or int), '
            f'got {type(val).__name__} ({val!r}).'
        )
    return val


def _strict_int(
    val: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if type(val) is not int:
        raise ModuleConfigError(
            f'{name} must be a strict int (not bool/float/str), got {type(val).__name__} ({val!r}).'
        )
    if min_value is not None and val < min_value:
        raise ModuleConfigError(f'{name} must be >= {min_value}, got {val}.')
    if max_value is not None and val > max_value:
        raise ModuleConfigError(f'{name} must be <= {max_value}, got {val}.')
    return val


def _strict_optional_float(val: Any, name: str, *, min_value: float | None = None) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ModuleConfigError(f'{name} must be a finite number or None, got {type(val).__name__} ({val!r}).')
    fval = float(val)
    if not np.isfinite(fval):
        raise ModuleConfigError(f'{name} must be finite, got {val!r}.')
    if min_value is not None and fval < min_value:
        raise ModuleConfigError(f'{name} must be >= {min_value}, got {fval}.')
    return fval


def _strict_allowed_flips(val: Any, name: str) -> tuple[bool, ...]:
    if not isinstance(val, (list, tuple)) or len(val) == 0:
        raise ModuleConfigError(f'{name} must be a non-empty list/tuple of booleans, got {val!r}.')
    out: list[bool] = []
    for idx, x in enumerate(val):
        b = _strict_bool(x, f'{name}[{idx}]')
        if b in out:
            raise ModuleConfigError(f'{name} contains duplicate flip entry {b!r}: {val!r}.')
        out.append(b)
    return tuple(out)


def _resolve_repo_path(p: str | Path) -> Path:
    path = Path(p).expanduser()
    if path.is_absolute():
        return path
    # When invoked from outside the repo, prefer an existing CWD-relative path if explicitly passed,
    # otherwise resolve relative to MOBILE_MANIPULATOR_ROOT for repo-bundled configs/fixtures.
    cwd_cand = Path.cwd() / path
    if cwd_cand.exists():
        return cwd_cand.resolve()
    return (MOBILE_MANIPULATOR_ROOT / path).resolve()


def _to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, '__dataclass_fields__'):
        return _to_jsonable(asdict(obj))
    return str(obj)


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _backend_meta(obj: Any, *, method_id: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    cls = type(obj)
    try:
        src_file = str(Path(inspect.getfile(cls)).resolve())
    except (TypeError, OSError):
        src_file = '<builtin>'
    info = dict(
        method_id=str(method_id),
        class_name=f'{cls.__module__}.{cls.__qualname__}',
        source_file=src_file,
        python_executable=sys.executable,
    )
    if extra:
        info.update(extra)
    return info


def _apply_override(cfg: dict[str, Any], expr: str) -> None:
    if '=' not in expr:
        raise ModuleConfigError(f'Override must have form key=value, got {expr!r}')
    key_path, raw_val = expr.split('=', 1)
    parts = [p.strip() for p in key_path.split('.') if p.strip()]
    if not parts:
        raise ModuleConfigError(f'Empty key path in override {expr!r}')
    try:
        val = load_strict_yaml_text(raw_val, location=f'--set {key_path}')
    except ConfigurationError as exc:
        raise ModuleConfigError(str(exc)) from exc
    cur = cfg
    for part in parts[:-1]:
        nxt = cur.get(part)
        if nxt is None:
            nxt = {}
            cur[part] = nxt
        elif not isinstance(nxt, dict):
            raise ModuleConfigError(
                f'Cannot traverse override path {key_path!r}: {part!r} is {type(nxt).__name__}, not a mapping.'
            )
        cur = nxt
    cur[parts[-1]] = val


def load_pipeline_config(
    config: str | Path | Mapping[str, Any],
    *,
    overrides: Sequence[str] = (),
) -> dict[str, Any]:
    """加载并严格校验 YAML/JSON/dict 配置，应用显式 `--set key=value` 覆盖。"""
    if isinstance(config, (str, Path)):
        path = _resolve_repo_path(config)
        if not path.exists():
            raise FileNotFoundError(f'Pipeline config file not found: {path}')
        try:
            raw = load_strict_mapping_file(path)
        except ConfigurationError as exc:
            raise ModuleConfigError(str(exc)) from exc
    elif isinstance(config, Mapping):
        raw = copy.deepcopy(dict(config))
    else:
        raise ModuleConfigError(f'Unsupported config type: {type(config).__name__}')

    if not isinstance(raw, dict):
        raise ModuleConfigError(f'Pipeline config root must be a mapping, got {type(raw).__name__}')

    cfg = copy.deepcopy(raw)
    for expr in overrides:
        _apply_override(cfg, str(expr))

    mode = cfg.get('mode')
    if mode not in _ALLOWED_MODES:
        raise ModuleConfigError(f'Invalid or missing mode={mode!r}. Valid modes: {list(_ALLOWED_MODES)}')

    unknown_top = sorted(set(cfg.keys()) - _ALLOWED_TOP_KEYS[mode])
    if unknown_top:
        raise ModuleConfigError(
            f'Unknown top-level config keys for mode={mode!r}: {unknown_top}. '
            f'Allowed keys: {sorted(_ALLOWED_TOP_KEYS[mode])}'
        )
    return cfg


def _resolve_case_dir(cfg: dict[str, Any]) -> tuple[Path, str | None]:
    explicit_case_id = cfg.get('case_id')
    if explicit_case_id is not None:
        if not isinstance(explicit_case_id, str) or not explicit_case_id.strip():
            raise ModuleConfigError(f'case_id must be a non-empty string, got {explicit_case_id!r}.')
        explicit_case_id = explicit_case_id.strip()

    if cfg.get('case_dir') is not None:
        cdir = _resolve_repo_path(cfg['case_dir'])
        return cdir, explicit_case_id
    if not explicit_case_id:
        raise ModuleConfigError('Config must specify either case_dir or case_id.')
    base = _resolve_repo_path(cfg.get('obs_replay_dir', DEFAULT_OBS_REPLAY_DIR))
    return base / explicit_case_id, explicit_case_id


def _load_checked_replay_case(
    cdir: Path,
    *,
    expected_case_id: str | None,
    requested_n_views: int,
    allow_fewer_views: bool,
):
    try:
        case = load_online_observation_case(
            cdir,
            max_views=requested_n_views,
            strict_view_count=(not allow_fewer_views),
        )
    except ValueError as exc:
        raise ModuleConfigError(str(exc)) from exc
    if expected_case_id is not None and case.case_id != expected_case_id:
        raise ModuleConfigError(
            f'Requested case_id={expected_case_id!r} conflicts with loaded case_id={case.case_id!r} in {cdir}.'
        )
    return case


def _prepare_cached_generator_params(
    gparams: dict[str, Any],
    *,
    case,
    requested_n_views: int,
) -> dict[str, Any]:
    """严格核对只读缓存参数与上层观测用例的一致性，禁止静默用缓存覆盖 case_id / n_views。"""
    params = dict(gparams)
    if 'cache_path' not in params or params['cache_path'] is None:
        raise ModuleConfigError('cached_proposals_readonly requires explicit grasp_generation.params.cache_path.')
    params['cache_path'] = str(_resolve_repo_path(params['cache_path']))

    actual_n_views = len(case.views)
    if 'case_id' in params and params['case_id'] is not None:
        if str(params['case_id']) != case.case_id:
            raise ModuleConfigError(
                f'Conflicting case_id: top-level observation is {case.case_id!r}, '
                f'but grasp_generation.params.case_id={params["case_id"]!r}.'
            )
    params['case_id'] = case.case_id

    if 'n_views' in params and params['n_views'] is not None:
        cache_nv = _strict_int(params['n_views'], 'grasp_generation.params.n_views', min_value=1)
        if cache_nv != actual_n_views or cache_nv != requested_n_views:
            raise ModuleConfigError(
                f'Conflicting n_views: requested_n_views={requested_n_views}, actual_n_views={actual_n_views}, '
                f'but grasp_generation.params.n_views={cache_nv}.'
            )
    elif actual_n_views != requested_n_views:
        raise ModuleConfigError(
            f'Cannot silently match cached_proposals_readonly when requested_n_views={requested_n_views} '
            f'!= actual_n_views={actual_n_views}.'
        )
    params['n_views'] = actual_n_views

    actual_base = [float(x) for x in case.base_pose_w]
    if 'expected_base_pose_w' in params and params['expected_base_pose_w'] is not None:
        raw_bp = params['expected_base_pose_w']
        if not isinstance(raw_bp, (list, tuple)) or len(raw_bp) != 3:
            raise ModuleConfigError(
                f'grasp_generation.params.expected_base_pose_w must be a 3-element sequence, got {raw_bp!r}.'
            )
        for idx, elem in enumerate(raw_bp):
            if isinstance(elem, bool) or not isinstance(elem, (int, float)) or not np.isfinite(float(elem)):
                raise ModuleConfigError(
                    f'grasp_generation.params.expected_base_pose_w[{idx}] must be a finite number, got {elem!r}.'
                )
        caller_bp = [float(x) for x in raw_bp]
        dpos = float(np.hypot(caller_bp[0] - actual_base[0], caller_bp[1] - actual_base[1]))
        dyaw = float(abs(np.arctan2(np.sin(caller_bp[2] - actual_base[2]), np.cos(caller_bp[2] - actual_base[2]))))
        if dpos > 1e-3 or dyaw > 1e-3:
            raise ModuleConfigError(
                f'Conflicting expected_base_pose_w: loaded observation base_pose_w={actual_base}, '
                f'but grasp_generation.params.expected_base_pose_w={caller_bp} '
                f'(dpos={dpos:.4f} m, dyaw={dyaw:.4f} rad). Cannot override observation pose to match cache.'
            )
    params['expected_base_pose_w'] = actual_base

    actual_views = [v.view_name for v in case.views]
    if 'expected_views' in params and params['expected_views'] is not None:
        raw_ev = params['expected_views']
        if isinstance(raw_ev, (str, bytes)) or not isinstance(raw_ev, (list, tuple)):
            raise ModuleConfigError(
                f'grasp_generation.params.expected_views must be a list of view names, got {raw_ev!r}.'
            )
        caller_views = [str(v) for v in raw_ev]
        if caller_views != actual_views:
            raise ModuleConfigError(
                f'Conflicting expected_views: loaded observation views={actual_views!r}, '
                f'but grasp_generation.params.expected_views={caller_views!r}. '
                'Cannot override observation view order to match a reordered cache.'
            )
    params['expected_views'] = actual_views
    return params


def _obs_provenance(case, *, requested_n_views: int, allow_fewer_views: bool) -> dict[str, Any]:
    return dict(
        case_id=case.case_id,
        case_dir=str(case.case_dir),
        requested_n_views=int(requested_n_views),
        available_n_views=int(case.available_n_views),
        actual_n_views=len(case.views),
        allow_fewer_views=bool(allow_fewer_views),
        view_count_shortfall=bool(len(case.views) < requested_n_views),
        view_names=[v.view_name for v in case.views],
        base_pose_w=[float(x) for x in case.base_pose_w],
        depth_unit=case.depth_unit,
        camera_frame_convention=case.camera_frame_convention,
        unverifiable_fields=list(case.unverifiable_fields),
    )


def _validate_section(sec: Any, *, name: str, allowed_keys: set[str]) -> dict[str, Any]:
    if not isinstance(sec, dict):
        raise ModuleConfigError(f'Section {name!r} must be a mapping, got {type(sec).__name__}')
    unknown = sorted(set(sec.keys()) - allowed_keys)
    if unknown:
        raise ModuleConfigError(f'Unknown keys in section {name!r}: {unknown}. Allowed: {sorted(allowed_keys)}')
    if 'params' in sec and sec['params'] is not None and not isinstance(sec['params'], dict):
        raise ModuleConfigError(f'{name}.params must be a mapping.')
    return sec


def _serialize_validation(v) -> dict[str, Any] | None:
    if v is None:
        return None
    return dict(
        valid=bool(v.valid),
        min_external_clearance_m=float(v.min_external_clearance_m),
        min_self_clearance_m=float(v.min_self_clearance_m),
        closest_external_pair=list(v.closest_external_pair) if v.closest_external_pair else None,
        closest_self_pair=list(v.closest_self_pair) if v.closest_self_pair else None,
        samples_checked=int(v.samples_checked),
        stage=str(v.stage),
        reason=str(v.reason),
    )


def _serialize_proposal(p) -> dict[str, Any]:
    return dict(
        candidate_id=p.candidate_id,
        source_method=p.source_method,
        grasp_center=[float(x) for x in p.grasp_center],
        approach_dir=[float(x) for x in p.approach_dir],
        closing_dir=[float(x) for x in p.closing_dir],
        predicted_width_m=float(p.predicted_width_m),
        frame_id=p.frame_id,
        units=p.units,
        raw_quality_score=(float(p.raw_quality_score) if p.raw_quality_score is not None else None),
        grasp_depth_m=(float(p.grasp_depth_m) if p.grasp_depth_m is not None else None),
        gripper_convention=p.gripper_convention,
        pregrasp_opening_m=(float(p.pregrasp_opening_m) if p.pregrasp_opening_m is not None else None),
        tcp_offset_z_m=(float(p.tcp_offset_z_m) if p.tcp_offset_z_m is not None else None),
        extract_clear_x_m=(float(p.extract_clear_x_m) if p.extract_clear_x_m is not None else None),
        metadata=_to_jsonable(p.metadata),
    )


def _run_segmentation(cfg: dict[str, Any]) -> dict[str, Any]:
    sec = _validate_section(
        cfg.get('segmentation', {}),
        name='segmentation',
        allowed_keys={'method', 'params', 'trial_key'},
    )
    method = str(sec.get('method', '')).strip()
    if not method:
        raise ModuleConfigError('segmentation.method is required.')
    params = dict(sec.get('params') or {})
    if 'checkpoint_path' in params and params['checkpoint_path'] is not None:
        params['checkpoint_path'] = str(_resolve_repo_path(params['checkpoint_path']))

    cdir, expected_case_id = _resolve_case_dir(cfg)
    v_idx = _strict_int(cfg.get('view_index', 0), 'view_index', min_value=0)
    case = _load_checked_replay_case(
        cdir,
        expected_case_id=expected_case_id,
        requested_n_views=v_idx + 1,
        allow_fewer_views=False,
    )
    vf = case.views[v_idx]

    seg = create_segmenter(method, **params)
    # 严禁将 oracle 掩膜注入在线语义分割网络！
    if method in ('oracle_controlled', 'degraded_controlled'):
        trial_key = str(sec.get('trial_key', f'{case.case_id}_v{v_idx}'))
        ctx: dict[str, Any] | None = dict(
            oracle_target_mask=vf.target_mask,
            oracle_obstacle_mask=vf.obstacle_mask,
            trial_key=trial_key,
        )
        if 'seed' in params:
            ctx['seed'] = int(params['seed'])
    elif method == 'replay_precomputed_masks':
        ctx = dict(
            target_mask=vf.target_mask,
            obstacle_mask=vf.obstacle_mask,
            mask_source=vf.mask_source,
        )
    else:
        ctx = None

    t0 = time.perf_counter()
    res = seg.predict(rgb=vf.rgb, target_class=case.target_class, depth_m=vf.depth_m, context=ctx)
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    extra = {}
    if hasattr(seg, 'checkpoint_path'):
        extra['checkpoint_path'] = str(seg.checkpoint_path)
    if hasattr(seg, 'device'):
        extra['device'] = str(seg.device)

    return dict(
        mode='segmentation',
        resolved_config=cfg,
        actual_backends=dict(segmentation=_backend_meta(seg, method_id=method, extra=extra)),
        case_id=case.case_id,
        view_index=v_idx,
        view_name=vf.view_name,
        target_class=case.target_class,
        result=dict(
            target_found=bool(res.target_found),
            target_confidence=float(res.target_confidence),
            target_pixels=int(res.target_mask.sum()),
            obstacle_pixels=int(res.obstacle_mask.sum()),
            target_mask_sha256=_sha256_array(res.target_mask),
            obstacle_mask_sha256=_sha256_array(res.obstacle_mask),
            segmentation_metadata=_to_jsonable(res.segmentation_metadata),
            wall_ms=dt_ms,
        ),
    )


def _run_grasp_generation(cfg: dict[str, Any]) -> dict[str, Any]:
    gsec = _validate_section(
        cfg.get('grasp_generation', {}),
        name='grasp_generation',
        allowed_keys={'method', 'params'},
    )
    method = str(gsec.get('method', '')).strip()
    if not method:
        raise ModuleConfigError('grasp_generation.method is required.')
    gparams = dict(gsec.get('params') or {})

    cdir, expected_case_id = _resolve_case_dir(cfg)
    requested_n_views = _strict_int(cfg.get('n_views', 2), 'n_views', min_value=1)
    allow_fewer_views = _strict_bool(cfg.get('allow_fewer_views', False), 'allow_fewer_views')
    eval_four_stages = _strict_bool(cfg.get('evaluate_four_stages', True), 'evaluate_four_stages')
    include_proposals = _strict_bool(cfg.get('include_proposals', False), 'include_proposals')
    k_plan_budget = _strict_int(cfg.get('k_plan_budget', 16), 'k_plan_budget', min_value=1)
    rm4d_min_cfg = _strict_optional_float(cfg.get('rm4d_min_threshold'), 'rm4d_min_threshold', min_value=0.0) if 'rm4d_min_threshold' in cfg else None

    case = _load_checked_replay_case(
        cdir,
        expected_case_id=expected_case_id,
        requested_n_views=requested_n_views,
        allow_fewer_views=allow_fewer_views,
    )
    actual_n_views = len(case.views)

    rsec = _validate_section(
        cfg.get('reachability', {'prior': 'none'}),
        name='reachability',
        allowed_keys={'prior', 'params'},
    )
    prior_id = str(rsec.get('prior', 'none')).strip()
    rparams = dict(rsec.get('params') or {})
    if 'map_path' in rparams and rparams['map_path'] is not None:
        rparams['map_path'] = str(_resolve_repo_path(rparams['map_path']))
    rm4d = create_reachability_prior(prior_id, **rparams)

    built = build_fusion_and_obs_from_replay(case, rm4d=rm4d)
    obs = built['obs']

    if method == 'cached_proposals_readonly':
        gparams = _prepare_cached_generator_params(
            gparams,
            case=case,
            requested_n_views=requested_n_views,
        )
    elif method == 'vgn_pretrained' and 'weights_path' in gparams and gparams['weights_path'] is not None:
        gparams['weights_path'] = str(_resolve_repo_path(gparams['weights_path']))

    gen = create_grasp_generator(method, **gparams)
    tg0 = time.perf_counter()
    props = gen.generate(obs)
    gen_ms = round((time.perf_counter() - tg0) * 1000.0, 2)

    source_kind = 'cached_readonly_replay' if method == 'cached_proposals_readonly' else 'live_online'
    g_extra: dict[str, Any] = dict(source_kind=source_kind)
    if hasattr(gen, 'cache_path'):
        g_extra['cache_path'] = str(gen.cache_path)
    if hasattr(gen, 'last_entry_meta') and gen.last_entry_meta:
        g_extra['cache_entry_meta'] = _to_jsonable(gen.last_entry_meta)
    if hasattr(gen, 'generator') and hasattr(gen.generator, 'weights_path'):
        g_extra['weights_path'] = str(gen.generator.weights_path)
    if hasattr(gen, 'generator') and hasattr(gen.generator, 'vgn_src_file'):
        g_extra['third_party_src'] = str(gen.generator.vgn_src_file)
    if hasattr(gen, 'generator') and hasattr(gen.generator, 'import_path'):
        g_extra['third_party_src'] = str(gen.generator.import_path)

    actual_backends: dict[str, Any] = dict(
        grasp_generation=_backend_meta(gen, method_id=method, extra=g_extra),
        reachability=(
            dict(method_id=prior_id, active=False)
            if rm4d is None
            else _backend_meta(rm4d, method_id=prior_id)
        ),
    )

    four_stage_out = None
    selection_prov: dict[str, Any] = dict(mode='not_evaluated', selected_candidate_id=None)
    planning_prov: dict[str, Any] = dict(executed=False, method_id=None, internal_ik_backend=None)
    if eval_four_stages:
        psec = _validate_section(
            cfg.get('grasp_planning', {'method': 'self_grasp_planner_6d'}),
            name='grasp_planning',
            allowed_keys={'method', 'params'},
        )
        pmethod = str(psec.get('method', 'self_grasp_planner_6d')).strip()
        pparams = dict(psec.get('params') or {})
        pparams.setdefault('table_height_m', float(case.floor_z_m))
        if pmethod != 'self_grasp_planner_6d':
            # 纯 CPU 静态校验规划器 ID 与参数合法性（禁止通过实例化 GPU 后端来拒绝非法组合！）
            from mobile_manipulator.modules.infrastructure import validate_method_params
            validate_method_params('grasp_planning', pmethod, pparams, location='grasp_generation.grasp_planning')
            raise UnsupportedCombinationError(
                f'four-stage batch evaluation in grasp_generation mode uses self_grasp_planner_6d; '
                f'to evaluate {pmethod!r}, use mode="full_plan".'
            )
        p_adapter = create_grasp_planner(pmethod, **pparams)
        actual_backends['grasp_planning'] = _backend_meta(
            p_adapter,
            method_id=pmethod,
            extra=dict(internal_ik_backend=p_adapter.internal_ik_backend),
        )
        adapter = GripperFrameAdapter()
        rm4d_min = rm4d_min_cfg if 'rm4d_min_threshold' in cfg else (0.05 if rm4d is not None else None)
        ev = evaluate_proposals_four_stages(
            props,
            obs,
            adapter=adapter,
            planner=p_adapter.planner,
            validator=built['online_validator'],
            q_plan_start=case.q_start_canon,
            k_plan_budget=k_plan_budget,
            rm4d=rm4d,
            rm4d_min_threshold=(None if rm4d_min is None else float(rm4d_min)),
            use_method_raw_score_order=True,
            enable_online_gripper_target_check=True,
            require_held_object_check=True,
            check_closing_sweep=True,
        )
        top_info = None
        if ev.planned_feasible:
            top = ev.planned_feasible[0]
            top_info = dict(
                candidate_id=top.adapted.proposal.candidate_id,
                pre_rank=int(top.pre_rank),
                rm4d_score=(None if top.rm4d_score is None else float(top.rm4d_score)),
                palm_gap_mm=float(top.palm_gap_mm),
                grasp=_to_jsonable(top.adapted.grasp),
                plan=dict(
                    valid=bool(top.plan.valid),
                    reason=str(top.plan.reason),
                    q_transit=list(top.plan.q_transit) if top.plan.q_transit is not None else None,
                    q_pregrasp=list(top.plan.q_pregrasp) if top.plan.q_pregrasp is not None else None,
                    q_grasp=list(top.plan.q_grasp) if top.plan.q_grasp is not None else None,
                    q_lift=list(top.plan.q_lift) if top.plan.q_lift is not None else None,
                    q_micro_lift=list(top.plan.q_micro_lift) if top.plan.q_micro_lift is not None else None,
                    q_extract_waypoints=[list(wp) for wp in top.plan.q_extract_waypoints],
                    flipped_180=bool(top.plan.flipped_180),
                    tcp_pos_err_m=float(top.plan.tcp_pos_err_m),
                    tcp_rot_err_deg=float(top.plan.tcp_rot_err_deg),
                    min_joint_margin_deg=float(top.plan.min_joint_margin_deg),
                    sigma_min_6d=float(top.plan.sigma_min_6d),
                    retract_mode=str(top.plan.retract_mode),
                    held_object_checked=bool(top.plan.held_object_checked),
                    held_object_proxy_source=str(top.plan.held_object_proxy_source),
                    pregrasp_validation=_serialize_validation(top.plan.pregrasp_validation),
                    approach_validation=_serialize_validation(top.plan.approach_validation),
                    closing_validation=_serialize_validation(top.plan.closing_validation),
                    extract_validation=_serialize_validation(top.plan.extract_validation),
                ),
            )
        four_stage_out = dict(
            n_stage1_raw=int(ev.n_stage1_raw_proposals),
            n_stage2_adapted_ok=int(ev.n_stage2_adapted_ok),
            n_stage2_l1_pass=int(ev.n_stage2_l1_pass),
            n_stage2_prefilter_pass=int(ev.n_stage2_prefilter_pass),
            n_stage3_entered_plan=int(ev.n_stage3_entered_plan),
            n_stage3_plan_feasible=int(ev.n_stage3_plan_feasible),
            stage2_reject_reasons=_to_jsonable(ev.stage2_reject_reasons),
            stage3_failure_stages=_to_jsonable(ev.stage3_failure_stages),
            held_object_checked=bool(ev.held_object_checked),
            held_object_proxy_source=str(ev.held_object_proxy_source),
            collision_audit_summary=_to_jsonable(ev.collision_audit_summary),
            feasible_ids=[it.adapted.proposal.candidate_id for it in ev.planned_feasible],
            top_feasible=top_info,
        )
        selection_prov = dict(
            mode='four_stage_online_prefilter_and_plan',
            k_plan_budget=k_plan_budget,
            rm4d_prior=prior_id,
            rm4d_min_threshold=(None if rm4d_min is None else float(rm4d_min)),
            selected_candidate_id=(top_info['candidate_id'] if top_info is not None else None),
            n_entered_plan=int(ev.n_stage3_entered_plan),
            n_plan_feasible=int(ev.n_stage3_plan_feasible),
        )
        planning_prov = dict(
            executed=True,
            method_id=pmethod,
            internal_ik_backend=p_adapter.internal_ik_backend,
            independent_obb_audit=True,
        )

    provenance = dict(
        candidate_source_mode=(
            'cached_proposals_readonly' if method == 'cached_proposals_readonly' else 'live_online_generation'
        ),
        observation=_obs_provenance(
            case, requested_n_views=requested_n_views, allow_fewer_views=allow_fewer_views
        ),
        candidate_generation=dict(
            method_id=method,
            source_kind=source_kind,
            cache_entry_meta=(_to_jsonable(gen.last_entry_meta) if hasattr(gen, 'last_entry_meta') and gen.last_entry_meta else None),
        ),
        candidate_selection=selection_prov,
        planning=planning_prov,
    )

    out: dict[str, Any] = dict(
        mode='grasp_generation',
        resolved_config=cfg,
        actual_backends=actual_backends,
        provenance=provenance,
        case_id=case.case_id,
        n_views=actual_n_views,
        requested_n_views=requested_n_views,
        available_n_views=int(case.available_n_views),
        actual_n_views=actual_n_views,
        view_names=[v.view_name for v in case.views],
        source_kind=source_kind,
        n_generated=len(props),
        gen_ms=gen_ms,
        candidate_ids=[p.candidate_id for p in props],
        four_stage=four_stage_out,
    )
    if include_proposals:
        out['proposals'] = [_serialize_proposal(p) for p in props]
    return out


def _run_ik(cfg: dict[str, Any]) -> dict[str, Any]:
    isec = _validate_section(
        cfg.get('ik', {}),
        name='ik',
        allowed_keys={'method', 'params'},
    )
    method = str(isec.get('method', '')).strip()
    if not method:
        raise ModuleConfigError('ik.method is required.')
    iparams = dict(isec.get('params') or {})

    fix_path = cfg.get('endpoints_fixture')
    if not fix_path:
        raise ModuleConfigError('ik mode requires endpoints_fixture path.')
    fpath = _resolve_repo_path(fix_path)
    if not fpath.exists():
        raise FileNotFoundError(f'IK endpoints fixture not found: {fpath}')
    raw_eps = json.loads(fpath.read_text(encoding='utf-8'))
    max_eps = cfg.get('max_endpoints')
    if max_eps is not None:
        max_eps_i = _strict_int(max_eps, 'max_endpoints', min_value=1)
        raw_eps = raw_eps[:max_eps_i]

    requests = [
        IKPoseRequest(
            uid=str(ep['uid']),
            base_pose_w=tuple(float(v) for v in ep['base_pose_w']),
            flange_pos_w=np.asarray(ep['flange_pos_w'], dtype=np.float64),
            flange_rot_w=np.asarray(ep['flange_rot_w'], dtype=np.float64),
            finger_gap_m=float(ep['finger_gap_m']),
            world_boxes=tuple(ep.get('world_boxes', ())),
            seeds_rad=(None if ep.get('seeds_rad') is None else np.asarray(ep['seeds_rad'], dtype=np.float64)),
            flip_180=ep.get('flip_180'),
            endpoint_role=str(ep.get('endpoint_role', '')),
        )
        for ep in raw_eps
    ]

    verify_only = _strict_bool(cfg.get('verify_only', False), 'verify_only')
    solver = create_ik_solver(method, **iparams)
    try:
        t0 = time.perf_counter()
        results = solver.solve_batch(requests, verify_only=verify_only)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        extra: dict[str, Any] = dict(supports_scene_collision=bool(solver.supports_scene_collision))
        if hasattr(solver, 'curobo_path'):
            extra['curobo_path'] = str(solver.curobo_path)
            extra['curobo_version'] = str(solver.curobo_version)
        bmeta = _backend_meta(solver, method_id=method, extra=extra)
    finally:
        solver.close()

    ser_results = []
    for r in results:
        ser_results.append(dict(
            uid=r.uid,
            backend_id=r.backend_id,
            flip_180=r.flip_180,
            endpoint_role=r.endpoint_role,
            any_success=bool(r.any_success),
            any_feasible=bool(r.any_feasible),
            verify_only=bool(r.verify_only),
            collision_checked_by_solver=bool(r.collision_checked_by_solver),
            requires_independent_obb_audit=bool(r.requires_independent_obb_audit),
            solve_ms=float(r.solve_ms),
            best_q_rad=(list(r.best_q_rad) if r.best_q_rad is not None else None),
            branches=[
                dict(
                    seed_index=int(b.seed_index),
                    q_rad=list(b.q_rad),
                    success=bool(b.success),
                    feasible=bool(b.feasible),
                    pos_err_m=float(b.pos_err_m),
                    rot_err_rad=float(b.rot_err_rad),
                    source_backend=str(b.source_backend),
                )
                for b in r.branches
            ],
        ))

    return dict(
        mode='ik',
        resolved_config=cfg,
        actual_backends=dict(ik=bmeta),
        endpoints_fixture=str(fpath),
        verify_only=verify_only,
        n_endpoints=len(ser_results),
        n_any_feasible=sum(1 for r in ser_results if r['any_feasible']),
        total_ms=total_ms,
        results=ser_results,
    )


def _run_full_plan(cfg: dict[str, Any]) -> dict[str, Any]:
    psec = _validate_section(
        cfg.get('grasp_planning', {}),
        name='grasp_planning',
        allowed_keys={'method', 'params'},
    )
    pmethod = str(psec.get('method', '')).strip()
    if not pmethod:
        raise ModuleConfigError('grasp_planning.method is required.')
    pparams = dict(psec.get('params') or {})
    # 静态校验规划器参数与禁用组合（绝不依赖实例化 GPU 后端才拒绝非法组合）
    from mobile_manipulator.modules.infrastructure import validate_method_params
    validate_method_params('grasp_planning', pmethod, pparams, location='pipeline.full_plan')

    requested_n_views = _strict_int(cfg.get('n_views', 2), 'n_views', min_value=1)
    allow_fewer_views = _strict_bool(cfg.get('allow_fewer_views', False), 'allow_fewer_views')
    override_flips = (
        _strict_allowed_flips(cfg['allowed_flips'], 'allowed_flips')
        if 'allowed_flips' in cfg and cfg['allowed_flips'] is not None
        else None
    )

    use_fixture = cfg.get('plan_case_fixture') is not None
    actual_backends: dict[str, Any] = {}
    if use_fixture:
        # Fixed fixture mode and live/replay generation mode are strictly mutually exclusive!
        forbidden_live_keys = [
            k for k in ('case_id', 'case_dir', 'grasp_generation', 'candidate_index')
            if cfg.get(k) is not None
        ]
        if forbidden_live_keys:
            raise ModuleConfigError(
                f'Fixed fixture mode (plan_case_fixture={cfg["plan_case_fixture"]!r}) is mutually exclusive '
                f'with live/replay generation keys: {forbidden_live_keys}. '
                'Set plan_case_fixture=null to run live/cached grasp generation in full_plan mode.'
            )

        fpath = _resolve_repo_path(cfg['plan_case_fixture'])
        if not fpath.exists():
            raise FileNotFoundError(f'Plan case fixture not found: {fpath}')
        rows = json.loads(fpath.read_text(encoding='utf-8'))
        if not isinstance(rows, list) or len(rows) == 0:
            raise ModuleConfigError(f'Plan case fixture must be a non-empty JSON list: {fpath}')

        tag_raw = cfg.get('case_tag')
        if tag_raw is not None:
            if not isinstance(tag_raw, str) or not tag_raw.strip():
                raise ModuleConfigError(f'case_tag must be a non-empty string, got {tag_raw!r}.')
            tag = tag_raw.strip()
            matches = [r for r in rows if r.get('tag') == tag]
            if not matches:
                raise ModuleConfigError(f'case_tag={tag!r} not found in {fpath}')
            if len(matches) > 1:
                raise ModuleConfigError(f'Ambiguous duplicate case_tag={tag!r} ({len(matches)} matches) in {fpath}')
            fc = matches[0]
        else:
            fc = rows[0]

        obs_root = _resolve_repo_path(cfg.get('obs_replay_dir', DEFAULT_OBS_REPLAY_DIR))
        case = _load_checked_replay_case(
            obs_root / str(fc['case_id']),
            expected_case_id=str(fc['case_id']),
            requested_n_views=requested_n_views,
            allow_fewer_views=allow_fewer_views,
        )
        # Verify fixture geometry metadata matches loaded online replay case
        fc_base = tuple(float(v) for v in fc['base_pose_w'])
        if not np.allclose(fc_base, case.base_pose_w, rtol=0.0, atol=1e-3):
            raise ModuleConfigError(
                f'Fixture {fc["tag"]!r} base_pose_w={list(fc_base)} conflicts with replay case '
                f'base_pose_w={list(case.base_pose_w)}.'
            )
        floor_z = float(fc['floor_z_m'])
        if abs(floor_z - float(case.floor_z_m)) > 1e-4:
            raise ModuleConfigError(
                f'Fixture {fc["tag"]!r} floor_z_m={floor_z} conflicts with replay case floor_z_m={case.floor_z_m}.'
            )

        built = build_fusion_and_obs_from_replay(case)
        gd = fc['grasp']
        grasp = GraspPose6D(**{
            k: (tuple(float(x) for x in v) if isinstance(v, list) else v)
            for k, v in gd.items()
        })
        t_spec_d = fc.get('target_object_spec')
        t_spec = (
            EstimatedObjectSpec(
                name=str(t_spec_d['name']),
                shape=str(t_spec_d['shape']),
                size=tuple(float(v) for v in t_spec_d['size']),
            )
            if t_spec_d is not None
            else None
        )
        T_t = (
            np.asarray(fc['target_world_pose'], dtype=np.float64)
            if fc.get('target_world_pose') is not None
            else None
        )
        source_allowed_flips = _strict_allowed_flips(
            fc.get('allowed_flips', [False, True]), 'fixture.allowed_flips'
        )
        if override_flips is not None:
            disallowed_req = [fl for fl in override_flips if fl not in source_allowed_flips]
            if disallowed_req:
                raise ModuleConfigError(
                    f'Requested allowed_flips={list(override_flips)} conflicts with fixture '
                    f'{fc["tag"]!r} allowed_flips={list(source_allowed_flips)} '
                    f'(disallowed: {disallowed_req}). Caller may only narrow allowed_flips, never override disallowed flips.'
                )
            allowed_flips = override_flips
        else:
            allowed_flips = source_allowed_flips
        hsrc = str(fc.get('held_object_proxy_source', 'est_geometry'))
        q_start = np.asarray(fc['q_start_canon'], dtype=np.float64)
        base_pose = fc_base
        cand_id = str(fc['candidate_id'])
        case_label = str(fc['tag'])
        cand_source_mode = 'fixed_plan_case_fixture'
        cand_gen_prov: dict[str, Any] = dict(
            mode='fixed_plan_case_fixture',
            fixture_path=str(fpath),
            case_tag=case_label,
            source_kind='fixed_fixture_replay',
        )
        cand_sel_prov: dict[str, Any] = dict(
            mode='fixed_fixture_case_tag',
            case_tag=case_label,
            selected_candidate_id=cand_id,
            source_allowed_flips=list(source_allowed_flips),
            allowed_flips=list(allowed_flips),
            adapted_ok=True,
        )
    else:
        if cfg.get('case_tag') is not None:
            raise ModuleConfigError(
                f'case_tag={cfg["case_tag"]!r} is only valid in fixed fixture mode (when plan_case_fixture is set).'
            )
        cdir, expected_case_id = _resolve_case_dir(cfg)
        case = _load_checked_replay_case(
            cdir,
            expected_case_id=expected_case_id,
            requested_n_views=requested_n_views,
            allow_fewer_views=allow_fewer_views,
        )
        built = build_fusion_and_obs_from_replay(case)
        gsec = _validate_section(
            cfg.get('grasp_generation', {'method': 'offcenter_analytical'}),
            name='grasp_generation',
            allowed_keys={'method', 'params'},
        )
        gmethod = str(gsec.get('method', 'offcenter_analytical')).strip()
        if not gmethod:
            raise ModuleConfigError('grasp_generation.method must be non-empty in live full_plan mode.')
        gparams = dict(gsec.get('params') or {})
        if gmethod == 'cached_proposals_readonly':
            gparams = _prepare_cached_generator_params(
                gparams,
                case=case,
                requested_n_views=requested_n_views,
            )
        elif gmethod == 'vgn_pretrained' and 'weights_path' in gparams and gparams['weights_path'] is not None:
            gparams['weights_path'] = str(_resolve_repo_path(gparams['weights_path']))

        gen = create_grasp_generator(gmethod, **gparams)
        g_extra: dict[str, Any] = dict(
            source_kind=('cached_readonly_replay' if gmethod == 'cached_proposals_readonly' else 'live_online')
        )
        if hasattr(gen, 'cache_path'):
            g_extra['cache_path'] = str(gen.cache_path)
        props = gen.generate(built['obs'])
        if hasattr(gen, 'last_entry_meta') and gen.last_entry_meta:
            g_extra['cache_entry_meta'] = _to_jsonable(gen.last_entry_meta)
        actual_backends['grasp_generation'] = _backend_meta(gen, method_id=gmethod, extra=g_extra)

        if not props:
            raise RuntimeError(f'Generator {gmethod!r} produced 0 proposals for {case.case_id}')
        c_idx = _strict_int(cfg.get('candidate_index', 0), 'candidate_index', min_value=0)
        if c_idx >= len(props):
            raise ModuleConfigError(
                f'candidate_index={c_idx} out of range for {len(props)} proposal(s) generated by {gmethod!r}.'
            )
        ad = GripperFrameAdapter().adapt(props[c_idx], built['obs'])
        if not ad.adapted_ok or ad.grasp is None:
            raise ModuleConfigError(
                f'Selected candidate index={c_idx} ({props[c_idx].candidate_id!r}) failed gripper frame '
                f'adaptation: {ad.reject_reason!r}.'
            )
        grasp = ad.grasp
        est = built['est']
        if est is not None and est.valid:
            t_spec = est.to_estimated_spec('estimated_target')
            T_t = est.world_pose_matrix()
            hsrc = 'est_geometry'
        else:
            t_spec, T_t, hmeta = build_online_held_proxy_from_points(
                built['obs'].target_points_w, floor_z_m=case.floor_z_m
            )
            hsrc = str(hmeta['source'])
        source_allowed_flips = _strict_allowed_flips(
            ad.proposal.metadata.get('allowed_flips', (False, True)), 'proposal.allowed_flips'
        )
        if override_flips is not None:
            disallowed_req = [fl for fl in override_flips if fl not in source_allowed_flips]
            if disallowed_req:
                raise ModuleConfigError(
                    f'Requested allowed_flips={list(override_flips)} conflicts with proposal '
                    f'{ad.proposal.candidate_id!r} allowed_flips={list(source_allowed_flips)} '
                    f'(disallowed: {disallowed_req}). Caller may only narrow allowed_flips, never override disallowed flips.'
                )
            allowed_flips = override_flips
        else:
            allowed_flips = source_allowed_flips
        q_start = case.q_start_canon
        base_pose = case.base_pose_w
        floor_z = float(case.floor_z_m)
        cand_id = str(ad.proposal.candidate_id)
        case_label = case.case_id
        cand_source_mode = (
            'cached_proposals_readonly' if gmethod == 'cached_proposals_readonly' else 'live_online_generation'
        )
        cand_gen_prov = dict(
            mode=cand_source_mode,
            method_id=gmethod,
            source_kind=g_extra['source_kind'],
            n_generated=len(props),
            cache_entry_meta=g_extra.get('cache_entry_meta'),
        )
        cand_sel_prov = dict(
            mode='explicit_candidate_index',
            candidate_index=c_idx,
            selected_candidate_id=cand_id,
            source_allowed_flips=list(source_allowed_flips),
            allowed_flips=list(allowed_flips),
            adapted_ok=bool(ad.adapted_ok),
            l1_ok=bool(ad.l1_ok),
            l1_reason=str(ad.l1_reason),
        )

    pparams.setdefault('table_height_m', floor_z)
    planner = create_grasp_planner(pmethod, **pparams)
    try:
        l1_ok, l1_reason = planner.check_geometry_applicable(grasp)
        online_col = check_adapted_grasp_online_collisions(
            grasp,
            built['obs'],
            allowed_flips=allowed_flips,
        )
        cand_sel_prov['l1_ok'] = bool(l1_ok)
        cand_sel_prov['l1_reason'] = str(l1_reason)
        cand_sel_prov['online_collision_ok'] = bool(online_col['ok'])
        cand_sel_prov['online_collision_reject_reason'] = str(online_col['reject_reason'])
        cand_sel_prov['online_collision_allowed_flips'] = list(online_col['allowed_flips'])
        cand_sel_prov['direct_index_bypasses_prefilter'] = bool(not use_fixture)

        res = planner.plan_grasp(
            q_start,
            grasp,
            base_pose,
            validator=built['online_validator'],
            scene_body_poses={},
            target_object_spec=t_spec,
            target_world_pose=T_t,
            allowed_flips=allowed_flips,
            held_object_proxy_source=hsrc,
            require_held_object_check=True,
            check_closing_sweep=True,
        )
        p_extra: dict[str, Any] = dict(internal_ik_backend=planner.internal_ik_backend)
        if hasattr(planner, 'curobo_path'):
            p_extra['curobo_path'] = str(planner.curobo_path)
            p_extra['curobo_version'] = str(planner.curobo_version)
        actual_backends['grasp_planning'] = _backend_meta(planner, method_id=pmethod, extra=p_extra)
    finally:
        planner.close()

    selected_flip_source_ok = bool(res.valid and (bool(res.flipped_180) in source_allowed_flips))
    selected_flip_online_col_ok = bool(res.valid and (bool(res.flipped_180) in online_col['allowed_flips']))
    submission_blocking_reasons: list[str] = []
    if not l1_ok:
        submission_blocking_reasons.append(f'l1:{l1_reason}')
    if not online_col['ok']:
        submission_blocking_reasons.append(f"online_collision:{online_col['reject_reason']}")
    elif res.valid and not selected_flip_online_col_ok:
        submission_blocking_reasons.append(
            f'selected_flip_rejected_by_online_collision:flip={bool(res.flipped_180)}'
        )
    if res.valid and not selected_flip_source_ok:
        submission_blocking_reasons.append(
            f'selected_flip_not_in_source_allowed_flips:flip={bool(res.flipped_180)}'
        )
    if not res.valid:
        submission_blocking_reasons.append(f'planner:{res.failure_stage}')
    if not res.independent_audit_valid:
        submission_blocking_reasons.append('independent_obb_audit_failed')
    eligible_for_physical_submission = bool(
        cand_sel_prov['adapted_ok']
        and l1_ok
        and online_col['ok']
        and res.valid
        and res.independent_audit_valid
        and selected_flip_source_ok
        and selected_flip_online_col_ok
    )
    direct_index_bypassed_prefilter = bool(
        (not use_fixture)
        and ((not l1_ok) or (not online_col['ok']) or (res.valid and not selected_flip_online_col_ok))
    )

    tp = res.trajectory_plan
    seg_endpoints: dict[str, list[float]] = {}
    seg_lengths: dict[str, int] = {}
    for sname, sarr in (res.segments or {}).items():
        arr = np.asarray(sarr, dtype=np.float64)
        seg_lengths[str(sname)] = int(len(arr))
        if len(arr) > 0:
            seg_endpoints[str(sname)] = [float(x) for x in arr[-1]]
    raw_p = res.raw_plan
    curobo_success = getattr(raw_p, 'curobo_success', None)
    used_home_unfold = getattr(raw_p, 'used_home_unfold', None)

    provenance = dict(
        candidate_source_mode=cand_source_mode,
        observation=_obs_provenance(
            case, requested_n_views=requested_n_views, allow_fewer_views=allow_fewer_views
        ),
        candidate_generation=cand_gen_prov,
        candidate_selection=cand_sel_prov,
        planning=dict(
            executed=True,
            method_id=pmethod,
            backend_id=res.backend_id,
            internal_ik_backend=res.internal_ik_backend,
            independent_obb_audit=True,
        ),
    )

    return dict(
        mode='full_plan',
        resolved_config=cfg,
        actual_backends=actual_backends,
        provenance=provenance,
        case_label=case_label,
        case_id=case.case_id,
        n_views=len(case.views),
        requested_n_views=requested_n_views,
        available_n_views=int(case.available_n_views),
        actual_n_views=len(case.views),
        view_names=[v.view_name for v in case.views],
        candidate_id=cand_id,
        grasp_input=_to_jsonable(grasp),
        result=dict(
            backend_id=res.backend_id,
            internal_ik_backend=res.internal_ik_backend,
            valid=bool(res.valid),
            backend_plan_valid=bool(res.valid),
            l1_geometry_ok=bool(l1_ok),
            l1_geometry_reason=str(l1_reason),
            online_collision_check=_to_jsonable(online_col),
            selected_flip_online_collision_ok=bool(selected_flip_online_col_ok),
            eligible_for_physical_submission=bool(eligible_for_physical_submission),
            submission_blocking_reasons=submission_blocking_reasons,
            direct_index_bypassed_prefilter=bool(direct_index_bypassed_prefilter),
            physical_executed=False,
            curobo_success=(None if curobo_success is None else bool(curobo_success)),
            used_home_unfold=(None if used_home_unfold is None else bool(used_home_unfold)),
            independent_audit_valid=bool(res.independent_audit_valid),
            reason=str(res.reason),
            failure_stage=str(res.failure_stage),
            flipped_180=bool(res.flipped_180),
            tcp_pos_err_m=float(res.tcp_pos_err_m),
            tcp_rot_err_deg=float(res.tcp_rot_err_deg),
            min_joint_margin_deg=float(res.min_joint_margin_deg),
            held_object_checked=bool(res.held_object_checked),
            held_object_proxy_source=str(res.held_object_proxy_source),
            q_transit=(list(tp.q_transit) if tp.q_transit is not None else None),
            q_pregrasp=(list(tp.q_pregrasp) if tp.q_pregrasp is not None else None),
            q_grasp=(list(tp.q_grasp) if tp.q_grasp is not None else None),
            q_lift=(list(tp.q_lift) if tp.q_lift is not None else None),
            q_micro_lift=(list(tp.q_micro_lift) if tp.q_micro_lift is not None else None),
            q_extract_waypoints=[list(wp) for wp in tp.q_extract_waypoints],
            segment_endpoints=seg_endpoints,
            segment_lengths=seg_lengths,
            pregrasp_validation=_serialize_validation(res.pregrasp_validation),
            approach_validation=_serialize_validation(res.approach_validation),
            closing_validation=_serialize_validation(res.closing_validation),
            extract_validation=_serialize_validation(res.extract_validation),
            backend_stage_status=_to_jsonable(res.backend_stage_status),
            timings_ms=_to_jsonable(res.timings_ms),
        ),
    )


def run_configured_pipeline(
    config: str | Path | Mapping[str, Any],
    *,
    overrides: Sequence[str] = (),
) -> dict[str, Any]:
    """根据 YAML/JSON/dict 配置与显式覆盖运行指定模块化流水线。"""
    cfg = load_pipeline_config(config, overrides=overrides)
    mode = cfg['mode']
    if mode == 'segmentation':
        return _run_segmentation(cfg)
    if mode == 'grasp_generation':
        return _run_grasp_generation(cfg)
    if mode == 'ik':
        return _run_ik(cfg)
    if mode == 'full_plan':
        return _run_full_plan(cfg)
    raise ModuleConfigError(f'Unsupported mode={mode!r}')


__all__ = [
    'DEFAULT_OBS_REPLAY_DIR',
    'load_pipeline_config',
    'run_configured_pipeline',
]
