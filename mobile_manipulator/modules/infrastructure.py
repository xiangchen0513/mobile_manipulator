"""统一基础设施配置系统：单一解析引擎、分层加载、严格两阶段静态校验、来源溯源与纯 CPU 体检。

配置分层优先级（由低到高，严格六层）：
  1. 公共方法参数默认值：``mobile_manipulator/config/algorithms/<category>.yaml``
  2. 可选场景工作区绑定：``scene``（自动推导）< 显式 ``mapping_workspace``（同一层内显式工作区高于自动推导并核对场景身份）
  3. 主配置选择与显式参数：``mobile_manipulator/config/infrastructure.yaml``（或用户传入路径，兼容旧单文件格式）
  4. 指定 profile 覆盖：``mobile_manipulator/config/profiles/<profile>.yaml``（按需显式指定）
  5. 实验显式覆盖：``experiment_overrides``
  6. CLI / 调用方显式覆盖：``overrides`` 与 ``param_overrides``

设计原则：
- ``load_infrastructure``、``Infrastructure.with_overrides``、CLI、``inspect_health``（doctor）与
  ``create`` 共享同一解析快照与同一资源绝对路径解析结果；
- 所有显式参数（含非当前选中方法）均执行拼写、严格类型与合并后跨字段范围校验；
- 仅读取/校验配置或体检时，绝不导入 torch / Isaac / cuRobo / nvblox / ultralytics 等重型依赖；
- 严格区分 ``config_valid``（可解析合法）、``dependencies_available``（依赖可导入）、
  ``resources_available``（资源存在）与 ``runtime_verified``（运行验证等级）；
- 任何配置或 profile 均不得直接授予物理执行资格（``eligible_for_physical_submission`` 恒为 ``False``）。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
from importlib import import_module
import importlib.util
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from mobile_manipulator.config.yaml_loader import (
    ALGORITHMS_CONFIG_DIR,
    PROFILES_CONFIG_DIR,
    ConfigurationError,
    load_strict_mapping_file,
)
from mobile_manipulator.modules.catalog import get_option, list_options
from mobile_manipulator.modules.spec import (
    ModuleConfigError,
    UnsupportedCombinationError,
)
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

DEFAULT_CONFIG = MOBILE_MANIPULATOR_ROOT / 'mobile_manipulator/config/infrastructure.yaml'

CONFIG_PRECEDENCE_ORDER: tuple[str, ...] = (
    'algorithm_defaults',
    'scene_workspace',
    'main_config',
    'profile',
    'experiment_overrides',
    'caller_overrides',
)

_UNSET = object()

# 配置中只接受目录中的可配置方法 ID（及显式允许禁用的 none），工厂路径由项目代码固定。
_FACTORIES: dict[str, tuple[str, str]] = {
    'segmentation': ('perception.segmentation', 'create_segmenter'),
    'mapping': ('perception.mappers.factory', 'create_volumetric_mapper'),
    'grasp_generation': ('grasping.generators', 'create_grasp_generator'),
    'reachability': ('kinematics.reachability', 'create_reachability_prior'),
    'ik': ('kinematics.ik', 'create_ik_solver'),
    'grasp_planning': ('planning.grasp_planners', 'create_grasp_planner'),
}

_ALGORITHM_YAML_FILES: dict[str, str] = {
    'segmentation': 'segmentation.yaml',
    'mapping': 'mapping.yaml',
    'grasp_generation': 'grasp_generation.yaml',
    'reachability': 'reachability.yaml',
    'ik': 'ik.yaml',
    'grasp_planning': 'planning.yaml',
}

# 允许显式配置为 none/disabled 的类别。
# reachability: none -> create() 返回 None（保持既有契约）；
# segmentation/mapping: none -> 显式禁用，禁止静默调用 create()（需 allow_disabled=True 显式接管）。
_DISABLEABLE_CATEGORIES: frozenset[str] = frozenset({'segmentation', 'mapping', 'reachability'})

_PATH_PARAM_KEYS: frozenset[str] = frozenset({
    'weights_path',
    'checkpoint_path',
    'map_path',
    'ckpt_dir',
    'gripper_dir',
    'asset_dir',
})

_VALID_DEGRADATION_CONDITIONS: frozenset[str] = frozenset({
    'N0_clean',
    'N1_mild',
    'N2_moderate',
    'N3_severe',
})

_DEVICE_RE = re.compile(r'^(?:cpu|auto|cuda(?::[0-9]+)?)$')

# 各可配置方法所依赖的轻量探测元数据（仅用 importlib.util.find_spec 与文件存在性检查，零重依赖导入）
_BACKEND_PROBES: dict[str, dict[str, Any]] = {
    'none': {'imports': (), 'resources': (), 'env_name': 'base_cpu', 'requires_cuda': False},
    'oracle_controlled': {'imports': ('numpy', 'scipy'), 'resources': (), 'env_name': 'base_cpu', 'requires_cuda': False},
    'degraded_controlled': {'imports': ('numpy', 'scipy'), 'resources': (), 'env_name': 'base_cpu', 'requires_cuda': False},
    'semantic_lite_unet': {
        'imports': ('torch',),
        'resources': (('checkpoint_path', 'generated/experiments/exp03b_observed_grasp_candidates/m2b3_checkpoints/best_lite_unet.pt'),),
        'env_name': 'env_curobo',
        'requires_cuda': False,
    },
    'yoloe_text_seg': {
        'imports': ('torch', 'ultralytics'),
        'resources': (('weights_path', 'generated/experiments/exp15_rgbd_mapping/weights/yoloe-26s-seg.pt'),),
        'env_name': 'env_vision_seg',
        'requires_cuda': True,
    },
    'yolo26_coco_seg': {
        'imports': ('torch', 'ultralytics'),
        'resources': (('weights_path', 'generated/experiments/exp15_rgbd_mapping/weights/yolo26s-seg.pt'),),
        'env_name': 'env_vision_seg',
        'requires_cuda': True,
    },
    'nvblox_torch_mapper': {
        'imports': ('torch', 'nvblox_torch'),
        'resources': (),
        'env_name': 'env_nvblox',
        'requires_cuda': True,
    },
    'curobo_v2_mapper': {
        'imports': ('torch', 'curobo'),
        'resources': (('third_party', 'third_party/curobo'),),
        'env_name': 'env_curobo',
        'requires_cuda': True,
    },
    'centered_analytical': {'imports': ('numpy', 'scipy'), 'resources': (), 'env_name': 'base_cpu', 'requires_cuda': False},
    'offcenter_analytical': {'imports': ('numpy', 'scipy'), 'resources': (), 'env_name': 'base_cpu', 'requires_cuda': False},
    'offcenter_pos_only': {'imports': ('numpy', 'scipy'), 'resources': (), 'env_name': 'base_cpu', 'requires_cuda': False},
    'vgn_pretrained': {
        'imports': ('torch',),
        'resources': (
            ('third_party', 'third_party/vgn/src'),
            ('weights_path', 'generated/weights/vgn/data/models/vgn_conv.pth'),
        ),
        'env_name': 'env_curobo',
        'requires_cuda': False,
    },
    'edgegrasp_std': {
        'imports': ('torch', 'torch_geometric', 'torch_cluster'),
        'resources': (
            ('third_party', 'third_party/edge_grasp_network'),
            ('ckpt_dir', 'third_party/edge_grasp_network/edge_grasp_net_pretrained_para/checkpoints'),
        ),
        'env_name': 'env_edgegrasp',
        'requires_cuda': False,
    },
    'vn_edgegrasp': {
        'imports': ('torch', 'torch_geometric', 'torch_cluster'),
        'resources': (
            ('third_party', 'third_party/edge_grasp_network'),
            ('ckpt_dir', 'third_party/edge_grasp_network/vn_edge_pretrained_para/checkpoints'),
        ),
        'env_name': 'env_edgegrasp',
        'requires_cuda': False,
    },
    'graspgenx_moe': {
        'imports': ('torch', 'trimesh'),
        'resources': (
            ('third_party', 'third_party/GraspGenX'),
            ('ckpt_dir', 'generated/weights/graspgenx/graspgenx_checkpoints'),
        ),
        'env_name': 'env_graspgenx',
        'requires_cuda': True,
    },
    'graspgenx_diff': {
        'imports': ('torch', 'trimesh'),
        'resources': (
            ('third_party', 'third_party/GraspGenX'),
            ('ckpt_dir', 'generated/weights/graspgenx/graspgenx_checkpoints'),
        ),
        'env_name': 'env_graspgenx',
        'requires_cuda': True,
    },
    'graspgenx_moe_dense_side': {
        'imports': ('torch', 'trimesh'),
        'resources': (
            ('third_party', 'third_party/GraspGenX'),
            ('ckpt_dir', 'generated/weights/graspgenx/graspgenx_checkpoints'),
        ),
        'env_name': 'env_graspgenx',
        'requires_cuda': True,
    },
    'comfort_rm4d': {
        'imports': ('numpy',),
        'resources': (('map_path', 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz'),),
        'env_name': 'base_cpu',
        'requires_cuda': False,
    },
    'dls_constrained_ik': {'imports': ('numpy', 'scipy'), 'resources': (), 'env_name': 'base_cpu', 'requires_cuda': False},
    'curobo_batch_ik': {
        'imports': ('torch', 'curobo'),
        'resources': (('third_party', 'third_party/curobo'),),
        'env_name': 'env_curobo',
        'requires_cuda': True,
    },
    'self_grasp_planner_6d': {'imports': ('numpy', 'scipy'), 'resources': (), 'env_name': 'base_cpu', 'requires_cuda': False},
    'curobo_grasp_planner': {
        'imports': ('torch', 'curobo'),
        'resources': (('third_party', 'third_party/curobo'),),
        'env_name': 'env_curobo',
        'requires_cuda': True,
    },
}

# 明确记录哪些入口读取统一配置，哪些历史实验仍使用独立实验配置
INFRASTRUCTURE_CONSUMERS_NOTE: dict[str, list[str]] = {
    'reads_infrastructure_yaml': [
        'mobile_manipulator.modules.load_infrastructure (Python API)',
        'python3 -B -m mobile_manipulator.modules {profile, doctor, profiles}',
        'tools/diagnostics/demo_infrastructure.py',
        'tools/diagnostics/example_01_inspect_infrastructure.py',
        'tools/diagnostics/example_02_cpu_grasp_and_ik.py',
        'tools/diagnostics/example_03_config_backend_switching.py',
        'tools/diagnostics/example_04_high_level_policy_skeleton.py',
    ],
    'standalone_experiment_configs': [
        'launch/experiments/exp11_module_check/configs/*.yaml (via modules/pipeline.py)',
        'launch/experiments/exp02..exp21E (historical frozen per-experiment scripts & CLI args)',
    ],
}


# ---------------------------------------------------------------------------
# 1. 严格参数类型与范围校验器（防止 bool("false") / NaN / Inf / 字段拼写错误 / 非法组合）
# ---------------------------------------------------------------------------

def _check_bool(val: Any, loc: str) -> bool:
    if type(val) is not bool:
        raise ModuleConfigError(
            f'{loc}: expected strict bool (True/False), got {type(val).__name__} ({val!r}).'
        )
    return val


def _check_int(
    val: Any,
    loc: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
    allow_none: bool = False,
) -> int | None:
    if val is None and allow_none:
        return None
    if type(val) is not int:
        raise ModuleConfigError(
            f'{loc}: expected strict int (not bool/float/str), got {type(val).__name__} ({val!r}).'
        )
    if min_val is not None and val < min_val:
        raise ModuleConfigError(f'{loc}: expected int >= {min_val}, got {val}.')
    if max_val is not None and val > max_val:
        raise ModuleConfigError(f'{loc}: expected int <= {max_val}, got {val}.')
    return val


def _check_float(
    val: Any,
    loc: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    exclusive_min: bool = False,
    allow_none: bool = False,
) -> float | None:
    if val is None and allow_none:
        return None
    if type(val) is bool or not isinstance(val, (int, float)):
        raise ModuleConfigError(
            f'{loc}: expected finite number (not bool/str), got {type(val).__name__} ({val!r}).'
        )
    fval = float(val)
    if not math.isfinite(fval):
        raise ModuleConfigError(f'{loc}: expected finite float, got {val!r}.')
    if min_val is not None:
        if exclusive_min and fval <= min_val:
            raise ModuleConfigError(f'{loc}: expected value > {min_val}, got {fval}.')
        if not exclusive_min and fval < min_val:
            raise ModuleConfigError(f'{loc}: expected value >= {min_val}, got {fval}.')
    if max_val is not None and fval > max_val:
        raise ModuleConfigError(f'{loc}: expected value <= {max_val}, got {fval}.')
    return fval


def _check_str(
    val: Any,
    loc: str,
    *,
    choices: Sequence[str] | frozenset[str] | None = None,
    allow_none: bool = False,
    allow_empty: bool = False,
) -> str | None:
    if val is None and allow_none:
        return None
    if not isinstance(val, str):
        raise ModuleConfigError(f'{loc}: expected str, got {type(val).__name__} ({val!r}).')
    s = val.strip()
    if not allow_empty and not s:
        raise ModuleConfigError(f'{loc}: expected non-empty str.')
    if choices is not None and s not in choices:
        raise ModuleConfigError(f'{loc}: invalid value {val!r}; allowed choices: {sorted(choices)}.')
    return val if allow_empty else s


def _check_device(val: Any, loc: str) -> str:
    s = _check_str(val, loc)
    if s is None or _DEVICE_RE.fullmatch(s) is None:
        raise ModuleConfigError(f'{loc}: invalid device {val!r}; expected cpu, auto, cuda, or cuda:N.')
    return s


def _check_path_str(val: Any, loc: str, *, project_root: Path, allow_none: bool = False) -> str | None:
    if val is None and allow_none:
        return None
    if not isinstance(val, (str, Path)):
        raise ModuleConfigError(f'{loc}: expected path string, got {type(val).__name__} ({val!r}).')
    raw = str(val).strip()
    if not raw:
        raise ModuleConfigError(f'{loc}: path must be a non-empty string.')
    p = Path(raw).expanduser()
    resolved = p.resolve() if p.is_absolute() else (project_root / p).resolve()
    return str(resolved)


def _check_vec3_float(
    val: Any,
    loc: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    exclusive_min: bool = False,
) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ModuleConfigError(f'{loc}: expected 3-element numeric sequence, got {val!r}.')
    out: list[float] = []
    for i, item in enumerate(val):
        fv = _check_float(item, f'{loc}[{i}]', min_val=min_val, max_val=max_val, exclusive_min=exclusive_min)
        if fv is None:
            raise ModuleConfigError(f'{loc}[{i}]: expected finite float, got None.')
        out.append(fv)
    return out


def _check_hw_int(val: Any, loc: str) -> list[int]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ModuleConfigError(f'{loc}: expected 2-element [height, width] integer sequence, got {val!r}.')
    h = _check_int(val[0], f'{loc}[0]', min_val=1, max_val=16384)
    w = _check_int(val[1], f'{loc}[1]', min_val=1, max_val=16384)
    if h is None or w is None:
        raise ModuleConfigError(f'{loc}: expected two positive integers, got {val!r}.')
    return [h, w]


def _check_str_seq(val: Any, loc: str) -> list[str]:
    if isinstance(val, (str, bytes)) or not isinstance(val, (list, tuple)) or len(val) == 0:
        raise ModuleConfigError(f'{loc}: expected non-empty list of strings, got {val!r}.')
    out: list[str] = []
    for i, item in enumerate(val):
        s = _check_str(item, f'{loc}[{i}]')
        if s is None:
            raise ModuleConfigError(f'{loc}[{i}]: expected non-empty str, got None.')
        out.append(s)
    return out


def _check_prompt_map(val: Any, loc: str) -> dict[str, tuple[str, ...]] | None:
    if val is None:
        return None
    if not isinstance(val, Mapping):
        raise ModuleConfigError(f'{loc}: expected mapping[str, list[str]], got {type(val).__name__}.')
    out: dict[str, tuple[str, ...]] = {}
    for k, v in val.items():
        ks = _check_str(k, f'{loc}.key')
        if ks is None:
            raise ModuleConfigError(f'{loc}.key: expected non-empty str.')
        if isinstance(v, (str, bytes)) or not isinstance(v, (list, tuple)):
            raise ModuleConfigError(f'{loc}[{ks!r}]: expected list of strings, got {v!r}.')
        vals: list[str] = []
        for idx, item in enumerate(v):
            si = _check_str(item, f'{loc}[{ks!r}][{idx}]')
            if si is None:
                raise ModuleConfigError(f'{loc}[{ks!r}][{idx}]: expected non-empty str.')
            vals.append(si)
        out[ks] = tuple(vals)
    return out


# 每个可配置方法允许的精确构造参数清单（与真实工厂/类签名 1:1 核对，拒绝拼写错误字段）
METHOD_ALLOWED_PARAMS: dict[str, frozenset[str]] = {
    'none': frozenset(),
    # segmentation
    'oracle_controlled': frozenset({'min_target_pixels'}),
    'degraded_controlled': frozenset({'condition_id', 'seed', 'min_target_pixels'}),
    'semantic_lite_unet': frozenset({
        'checkpoint_path', 'device', 'pixel_prob_thresh', 'min_component_pixels',
        'min_target_pixels', 'min_target_confidence', 'min_obstacle_pixels', 'num_cpu_threads',
    }),
    'yoloe_text_seg': frozenset({
        'weights_path', 'text_prompts', 'strict_prompt_map', 'broad_prompt_map',
        'match_mode', 'device', 'imgsz', 'conf_thresh', 'iou_thresh',
        'min_target_pixels', 'synonym_dedup_iou',
    }),
    'yolo26_coco_seg': frozenset({
        'weights_path', 'strict_coco_map', 'broad_coco_map',
        'match_mode', 'device', 'imgsz', 'conf_thresh', 'iou_thresh',
        'min_target_pixels', 'synonym_dedup_iou',
    }),
    # mapping
    'nvblox_torch_mapper': frozenset({
        'grid_center_w', 'extent_meters_xyz', 'voxel_size_m', 'esdf_voxel_size_m',
        'truncation_distance_vox', 'depth_min_m', 'depth_max_m', 'esdf_max_distance_m',
        'device', 'data_source',
    }),
    'curobo_v2_mapper': frozenset({
        'grid_center_w', 'extent_meters_xyz', 'tsdf_voxel_size_m', 'esdf_voxel_size_m',
        'truncation_distance_m', 'image_hw', 'depth_min_m', 'depth_max_m',
        'frustum_decay_factor', 'decay_factor', 'minimum_tsdf_weight',
        'device', 'data_source',
    }),
    # grasp_generation
    'centered_analytical': frozenset({'palm_min_gap_m'}),
    'offcenter_analytical': frozenset({
        'enable_front_offset', 'enable_lateral_offset', 'enable_broadside_top_oblique',
        'palm_min_gap_m', 'target_palm_gap_m', 'min_insertion_depth_m',
        'min_contact_length_z_m', 'extract_safety_margin_m', 'pregrasp_margin_m',
        'max_tcp_offset_z_m', 'eccentric_score_penalty_per_cm',
    }),
    'offcenter_pos_only': frozenset({
        'enable_front_offset', 'enable_lateral_offset', 'enable_broadside_top_oblique',
        'palm_min_gap_m', 'target_palm_gap_m', 'min_insertion_depth_m',
        'min_contact_length_z_m', 'extract_safety_margin_m', 'pregrasp_margin_m',
        'max_tcp_offset_z_m', 'eccentric_score_penalty_per_cm',
    }),
    'vgn_pretrained': frozenset({
        'weights_path', 'device', 'qual_threshold', 'min_width_m', 'max_width_m',
        'nms_filter_size', 'gaussian_filter_sigma', 'use_open3d_if_available',
        'target_associated_only',
    }),
    'edgegrasp_std': frozenset({
        'ckpt_dir', 'device', 'voxel_size_m', 'sample_number', 'ball_radius_m',
        'max_edges_per_call', 'seed', 'max_return_grasps', 'min_prob',
    }),
    'vn_edgegrasp': frozenset({
        'ckpt_dir', 'device', 'voxel_size_m', 'sample_number', 'ball_radius_m',
        'max_edges_per_call', 'seed', 'max_return_grasps', 'min_prob',
    }),
    'graspgenx_moe': frozenset({
        'ckpt_dir', 'gripper_dir', 'num_grasps', 'seed', 'obb_density',
        'branch_filter', 'method_label',
    }),
    'graspgenx_diff': frozenset({
        'ckpt_dir', 'gripper_dir', 'num_grasps', 'seed', 'obb_density',
        'branch_filter', 'method_label',
    }),
    'graspgenx_moe_dense_side': frozenset({
        'ckpt_dir', 'gripper_dir', 'num_grasps', 'seed', 'obb_density',
        'branch_filter', 'method_label',
    }),
    # reachability
    'comfort_rm4d': frozenset({'map_path'}),
    # ik
    'dls_constrained_ik': frozenset({
        'max_iter', 'damping', 'pos_tol', 'rot_tol', 'require_scene_collision',
    }),
    'curobo_batch_ik': frozenset({
        'capacity', 'asset_dir', 'multi_env', 'num_seeds', 'seed', 'diagnostic', 'per_slot',
    }),
    # grasp_planning
    'self_grasp_planner_6d': frozenset({'table_height_m', 'ik_backend'}),
    'curobo_grasp_planner': frozenset({
        'table_height_m', 'ik_backend', 'limit_mode', 'max_cuboids',
        'collision_sphere_buffer', 'optimizer_collision_activation_distance',
        'position_tolerance', 'orientation_tolerance', 'num_ik_seeds',
        'num_trajopt_seeds', 'interpolation_dt', 'use_cuda_graph',
        'warmup_iterations', 'include_target_in_pregrasp_scene',
    }),
}


def _valid_configurable_map() -> dict[str, str]:
    return {o.option_id: o.category_id for o in list_options(availability='configurable')}


def _normalize_method_id(category: str, method: Any, *, location: str) -> str:
    if not isinstance(method, str) or not method.strip():
        raise ModuleConfigError(f'{location}: {category} method must be a non-empty string, got {method!r}.')
    mid = method.strip()
    if mid == 'disabled':
        mid = 'none'
    if mid == 'none':
        if category not in _DISABLEABLE_CATEGORIES:
            raise ModuleConfigError(
                f'{location}: category {category!r} cannot be disabled ("none"); '
                f'disableable categories: {sorted(_DISABLEABLE_CATEGORIES)}.'
            )
        return 'none'
    valid = _valid_configurable_map()
    if valid.get(mid) != category:
        available = sorted(k for k, v in valid.items() if v == category)
        if category in _DISABLEABLE_CATEGORIES:
            available.append('none')
        if mid in valid:
            raise ModuleConfigError(
                f'{location}: cross-category method {mid!r} belongs to {valid[mid]!r}, not {category!r}. '
                f'Valid choices for {category!r}: {available}.'
            )
        raise ModuleConfigError(
            f'{location}: invalid {category}={method!r}. Valid choices: {available}.'
        )
    return mid


def validate_method_params(
    category: str,
    method: str,
    params: Mapping[str, Any] | None,
    *,
    project_root: Path = MOBILE_MANIPULATOR_ROOT,
    location: str = '<config>',
    check_cross_field: bool = True,
) -> dict[str, Any]:
    """对单个方法的构造参数执行纯 CPU 静态校验。

    两阶段分离：
    - 阶段 1（始终执行）：参数归属、拼写、严格类型、单字段合法范围与路径归一；
    - 阶段 2（``check_cross_field=True`` 时执行）：合并后跨字段上下界关系与非法组合校验。
    """
    if category not in _FACTORIES:
        raise ModuleConfigError(f'{location}: unknown infrastructure category {category!r}.')
    mid = _normalize_method_id(category, method, location=location)
    if params is None:
        raw: dict[str, Any] = {}
    elif isinstance(params, Mapping):
        raw = deepcopy(dict(params))
    else:
        raise ModuleConfigError(f'{location}: params for {mid!r} must be a mapping, got {type(params).__name__}.')

    allowed = METHOD_ALLOWED_PARAMS.get(mid)
    if allowed is None:
        raise ModuleConfigError(f'{location}: no parameter schema registered for method {mid!r}.')
    if mid == 'none' and raw:
        raise ModuleConfigError(
            f'{location}: disabled method {category}="none" accepts no parameters, got {sorted(raw)}.'
        )
    unknown = sorted(set(raw.keys()) - allowed)
    if unknown:
        raise ModuleConfigError(
            f'{location}: unknown parameter(s) for {mid!r}: {unknown}. Allowed: {sorted(allowed)}.'
        )

    out: dict[str, Any] = {}
    for k, v in raw.items():
        loc = f'{location}:{mid}.{k}'
        if k in _PATH_PARAM_KEYS:
            out[k] = _check_path_str(v, loc, project_root=project_root, allow_none=(k in ('ckpt_dir', 'gripper_dir', 'asset_dir')))
        elif k == 'device':
            out[k] = _check_device(v, loc)
        elif k == 'match_mode':
            out[k] = _check_str(v, loc, choices=('strict', 'broad'))
        elif k == 'condition_id':
            out[k] = _check_str(v, loc, choices=_VALID_DEGRADATION_CONDITIONS)
        elif k == 'diagnostic':
            out[k] = _check_str(v, loc, choices=('raw', 'kin', 'self', 'full'))
        elif k == 'limit_mode':
            out[k] = _check_str(v, loc, choices=('comfort', 'raw_hw_offline_diag_only'))
        elif k == 'obb_density':
            out[k] = _check_str(v, loc, choices=('sparse', 'dense', 'dense-topandside'))
        elif k in ('branch_filter', 'method_label'):
            out[k] = _check_str(v, loc, allow_none=True)
        elif k == 'data_source':
            out[k] = _check_str(v, loc)
        elif k == 'text_prompts':
            out[k] = _check_str_seq(v, loc)
        elif k in ('strict_prompt_map', 'broad_prompt_map', 'strict_coco_map', 'broad_coco_map'):
            out[k] = _check_prompt_map(v, loc)
        elif k == 'grid_center_w':
            out[k] = _check_vec3_float(v, loc)
        elif k == 'extent_meters_xyz':
            out[k] = _check_vec3_float(v, loc, min_val=0.0, max_val=50.0, exclusive_min=True)
        elif k == 'image_hw':
            out[k] = _check_hw_int(v, loc)
        elif k in ('voxel_size_m', 'tsdf_voxel_size_m', 'esdf_voxel_size_m'):
            out[k] = _check_float(
                v, loc, min_val=0.0, max_val=1.0, exclusive_min=True,
                allow_none=(mid == 'nvblox_torch_mapper' and k == 'esdf_voxel_size_m'),
            )
        elif k in ('truncation_distance_vox', 'truncation_distance_m', 'esdf_max_distance_m'):
            out[k] = _check_float(v, loc, min_val=0.0, exclusive_min=True)
        elif k in ('depth_min_m', 'depth_max_m'):
            out[k] = _check_float(v, loc, min_val=0.0, max_val=100.0, exclusive_min=True)
        elif k in ('frustum_decay_factor', 'decay_factor'):
            out[k] = _check_float(v, loc, min_val=0.0, max_val=1.0, exclusive_min=True)
        elif k == 'minimum_tsdf_weight':
            out[k] = _check_float(v, loc, min_val=0.0, exclusive_min=False)
        elif k in ('conf_thresh', 'iou_thresh', 'synonym_dedup_iou'):
            out[k] = _check_float(v, loc, min_val=0.0, max_val=1.0, exclusive_min=True)
        elif k in ('pixel_prob_thresh', 'min_target_confidence', 'qual_threshold', 'min_prob'):
            out[k] = _check_float(v, loc, min_val=0.0, max_val=1.0, exclusive_min=False)
        elif k == 'imgsz':
            out[k] = _check_int(v, loc, min_val=32, max_val=4096)
        elif k in ('min_target_pixels', 'min_component_pixels'):
            out[k] = _check_int(v, loc, min_val=1)
        elif k == 'min_obstacle_pixels':
            out[k] = _check_int(v, loc, min_val=0)
        elif k == 'num_cpu_threads':
            out[k] = _check_int(v, loc, min_val=1, allow_none=True)
        elif k == 'seed':
            out[k] = _check_int(v, loc, min_val=0)
        elif k in (
            'max_return_grasps', 'num_grasps', 'sample_number', 'max_edges_per_call',
            'nms_filter_size', 'capacity', 'num_seeds', 'max_iter', 'max_cuboids',
            'num_ik_seeds', 'num_trajopt_seeds',
        ):
            out[k] = _check_int(v, loc, min_val=1)
        elif k == 'warmup_iterations':
            out[k] = _check_int(v, loc, min_val=0)
        elif k in (
            'enable_front_offset', 'enable_lateral_offset', 'enable_broadside_top_oblique',
            'use_open3d_if_available', 'target_associated_only',
            'multi_env', 'per_slot', 'use_cuda_graph', 'include_target_in_pregrasp_scene',
            'require_scene_collision',
        ):
            out[k] = _check_bool(v, loc)
        elif k in (
            'palm_min_gap_m', 'target_palm_gap_m', 'min_insertion_depth_m',
            'min_contact_length_z_m', 'extract_safety_margin_m', 'pregrasp_margin_m',
            'max_tcp_offset_z_m', 'eccentric_score_penalty_per_cm',
            'gaussian_filter_sigma', 'collision_sphere_buffer',
            'optimizer_collision_activation_distance',
        ):
            out[k] = _check_float(v, loc, min_val=0.0, exclusive_min=False)
        elif k in (
            'min_width_m', 'max_width_m', 'ball_radius_m', 'damping',
            'pos_tol', 'rot_tol', 'position_tolerance', 'orientation_tolerance',
            'interpolation_dt',
        ):
            out[k] = _check_float(v, loc, min_val=0.0, exclusive_min=True)
        elif k == 'table_height_m':
            out[k] = _check_float(v, loc, min_val=-2.0, max_val=5.0)
        elif k == 'ik_backend':
            out[k] = _check_str(v, loc, allow_none=True)
        else:
            raise ModuleConfigError(f'{loc}: unhandled schema field {k!r}.')

    if not check_cross_field:
        return out

    # --- 阶段 2：跨字段范围与非法组合静态校验（在所有覆盖层合并完成后执行） ---
    if 'depth_min_m' in out or 'depth_max_m' in out:
        dmin = out.get('depth_min_m', 0.05)
        dmax = out.get('depth_max_m', 2.50)
        if dmin >= dmax:
            raise ModuleConfigError(
                f'{location}:{mid}: depth_min_m ({dmin}) must be strictly < depth_max_m ({dmax}).'
            )

    if 'min_width_m' in out or 'max_width_m' in out:
        wmin = out.get('min_width_m', 0.010)
        wmax = out.get('max_width_m', 0.070)
        if wmin >= wmax:
            raise ModuleConfigError(
                f'{location}:{mid}: min_width_m ({wmin}) must be strictly < max_width_m ({wmax}).'
            )

    if mid in ('nvblox_torch_mapper', 'curobo_v2_mapper'):
        if out.get('device') == 'cpu':
            raise UnsupportedCombinationError(
                f"Mapper {mid!r} requires CUDA GPU and cannot run with device='cpu'; "
                "use mapping='none' for CPU-only profiles."
            )
        ext = out.get('extent_meters_xyz')
        esdf_vs = out.get('esdf_voxel_size_m')
        if esdf_vs is None and mid == 'nvblox_torch_mapper':
            esdf_vs = out.get('voxel_size_m')
        if ext is not None and esdf_vs is not None:
            for ax_idx, ext_val in enumerate(ext):
                if int(round(ext_val / esdf_vs)) < 1:
                    raise ModuleConfigError(
                        f'{location}:{mid}: extent_meters_xyz[{ax_idx}] ({ext_val}) is smaller than '
                        f'esdf_voxel_size_m ({esdf_vs}), resulting in 0 grid cells.'
                    )
        tsdf_vs = out.get('tsdf_voxel_size_m')
        if ext is not None and tsdf_vs is not None:
            for ax_idx, ext_val in enumerate(ext):
                if int(round(ext_val / tsdf_vs)) < 1:
                    raise ModuleConfigError(
                        f'{location}:{mid}: extent_meters_xyz[{ax_idx}] ({ext_val}) is smaller than '
                        f'tsdf_voxel_size_m ({tsdf_vs}), resulting in 0 grid cells.'
                    )

    if mid == 'dls_constrained_ik' and out.get('require_scene_collision', False):
        raise UnsupportedCombinationError(
            "IK backend 'dls_constrained_ik' is kinematic-only and cannot satisfy require_scene_collision=True."
        )

    if mid == 'self_grasp_planner_6d':
        ik_b = out.get('ik_backend')
        if ik_b is not None and ik_b != 'dls_constrained_ik':
            raise UnsupportedCombinationError(
                f"Planner 'self_grasp_planner_6d' internally binds 'dls_constrained_ik' "
                f"and rejects ik_backend={ik_b!r}."
            )
    elif mid == 'curobo_grasp_planner':
        ik_b = out.get('ik_backend')
        if ik_b is not None and ik_b != 'curobo_internal_ik':
            raise UnsupportedCombinationError(
                f"Planner 'curobo_grasp_planner' internally binds 'curobo_internal_ik' "
                f"and rejects ik_backend={ik_b!r}."
            )

    return out


# ---------------------------------------------------------------------------
# 2. 分层配置文件读取（algorithms/*.yaml 与 profiles/*.yaml）
# ---------------------------------------------------------------------------

def _load_algorithm_defaults(
    algorithms_dir: Path,
    *,
    project_root: Path,
    legacy_single_file_only: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """严格读取六类方法默认参数文件；显式路径错误或分文件缺失必须报错，禁止静默退回空字典。"""
    if legacy_single_file_only:
        return {}, {}
    if not algorithms_dir.is_dir():
        raise ModuleConfigError(
            f'Algorithms config directory not found: {algorithms_dir}. '
            'Refusing to silently fall back to constructor defaults.'
        )
    defaults: dict[str, dict[str, Any]] = {}
    sources: dict[str, str] = {}
    for cat, fname in _ALGORITHM_YAML_FILES.items():
        fpath = algorithms_dir / fname
        if not fpath.is_file():
            raise ModuleConfigError(
                f'Required algorithm defaults file missing: {fpath}. '
                'Refusing to silently fall back to constructor defaults.'
            )
        try:
            data = load_strict_mapping_file(fpath)
        except ConfigurationError as exc:
            raise ModuleConfigError(str(exc)) from exc
        extra_keys = set(data.keys()) - {'category', 'params'}
        if extra_keys:
            raise ModuleConfigError(f'{fpath}: unknown keys {sorted(extra_keys)}; expected category and params.')
        if data.get('category') != cat:
            raise ModuleConfigError(f'{fpath}: expected category={cat!r}, got {data.get("category")!r}.')
        raw_params = data.get('params')
        if not isinstance(raw_params, dict):
            raise ModuleConfigError(f'{fpath}: params must be a mapping by method ID.')
        for mid, mparams in raw_params.items():
            norm_mid = _normalize_method_id(cat, mid, location=str(fpath))
            if norm_mid == 'none':
                if mparams:
                    raise ModuleConfigError(f'{fpath}: disabled method "none" cannot have params.')
                continue
            if not isinstance(mparams, dict):
                raise ModuleConfigError(f'{fpath}: params.{mid} must be a mapping.')
            checked = validate_method_params(
                cat, norm_mid, mparams,
                project_root=project_root,
                location=str(fpath),
                check_cross_field=False,
            )
            defaults[norm_mid] = checked
            sources[norm_mid] = f'algorithms/{fname}'
    return defaults, sources


def _resolve_profile_path(profile: str | Path, *, profiles_dir: Path) -> Path:
    p_raw = Path(profile)
    if p_raw.suffix.lower() in ('.yaml', '.yml', '.json') or p_raw.is_absolute() or len(p_raw.parts) > 1:
        cand = p_raw.expanduser()
        if not cand.is_file():
            raise ModuleConfigError(f'Infrastructure profile file not found: {cand}')
        return cand.resolve()
    name = str(profile).strip()
    if not name:
        raise ModuleConfigError('Profile name must be non-empty.')
    cand = profiles_dir / f'{name}.yaml'
    if not cand.is_file():
        available = sorted(p.stem for p in profiles_dir.glob('*.yaml')) if profiles_dir.is_dir() else []
        raise ModuleConfigError(f'Unknown infrastructure profile {profile!r}. Available profiles: {available}')
    return cand.resolve()


def _parse_profile_file(p_path: Path, *, project_root: Path) -> tuple[dict[str, Any], dict[str, str], dict[str, dict[str, Any]]]:
    """严格解析单个 profile YAML 文件：所有布尔元数据必须为严格 bool，所有参数必须合法。"""
    try:
        pdata = load_strict_mapping_file(p_path)
    except ConfigurationError as exc:
        raise ModuleConfigError(str(exc)) from exc
    allowed_pkeys = {
        'profile_id', 'description', 'requires_gpu', 'controlled_oracle',
        'online_autonomous_eligible', 'coverage_notes', 'environment_notes',
        'selection', 'params',
    }
    unk_p = set(pdata.keys()) - allowed_pkeys
    if unk_p:
        raise ModuleConfigError(f'{p_path}: unknown profile keys {sorted(unk_p)}.')

    p_id = _check_str(pdata.get('profile_id', p_path.stem), f'{p_path}:profile_id')
    assert p_id is not None
    desc = _check_str(pdata.get('description', ''), f'{p_path}:description', allow_empty=True) or ''
    cov_notes = _check_str(pdata.get('coverage_notes', ''), f'{p_path}:coverage_notes', allow_empty=True) or ''
    env_notes = _check_str(pdata.get('environment_notes', ''), f'{p_path}:environment_notes', allow_empty=True) or ''

    req_gpu = _check_bool(pdata['requires_gpu'], f'{p_path}:requires_gpu') if 'requires_gpu' in pdata else False
    ctrl_oracle = _check_bool(pdata['controlled_oracle'], f'{p_path}:controlled_oracle') if 'controlled_oracle' in pdata else False
    online_elig = (
        _check_bool(pdata['online_autonomous_eligible'], f'{p_path}:online_autonomous_eligible')
        if 'online_autonomous_eligible' in pdata else False
    )

    p_sel_raw = pdata.get('selection')
    if not isinstance(p_sel_raw, dict) or not p_sel_raw:
        raise ModuleConfigError(f'{p_path}: profile requires a non-empty selection mapping.')
    p_sel: dict[str, str] = {}
    for cat, mid in p_sel_raw.items():
        if cat not in _FACTORIES:
            raise ModuleConfigError(f'{p_path}: unknown category {cat!r} in profile selection.')
        p_sel[cat] = _normalize_method_id(cat, mid, location=str(p_path))

    valid = _valid_configurable_map()
    p_params_raw = pdata.get('params')
    if p_params_raw is None:
        p_params_raw = {}
    if not isinstance(p_params_raw, dict):
        raise ModuleConfigError(f'{p_path}: profile params must be a mapping.')
    p_params: dict[str, dict[str, Any]] = {}
    for mid, mparams in p_params_raw.items():
        if mid in ('none', 'disabled'):
            if mparams:
                raise ModuleConfigError(f'{p_path}: disabled method {mid!r} cannot have params.')
            continue
        if mid not in valid or not isinstance(mparams, dict):
            raise ModuleConfigError(f'{p_path}: invalid profile params section for {mid!r}.')
        p_params[mid] = validate_method_params(
            valid[mid], mid, mparams,
            project_root=project_root,
            location=str(p_path),
            check_cross_field=False,
        )

    meta = {
        'profile_id': p_id,
        'path': str(p_path),
        'description': desc,
        'requires_gpu': req_gpu,
        'controlled_oracle': ctrl_oracle,
        'online_autonomous_eligible': online_elig,
        'declared_requires_gpu': req_gpu,
        'declared_controlled_oracle': ctrl_oracle,
        'declared_online_autonomous_eligible': online_elig,
        'coverage_notes': cov_notes,
        'environment_notes': env_notes,
    }
    return meta, p_sel, p_params


def list_profiles(*, profiles_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """列出全部内置基础设施配置组合（profiles/*.yaml）及其严格校验后的元数据。"""
    pdir = Path(profiles_dir) if profiles_dir is not None else PROFILES_CONFIG_DIR
    if not pdir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for fpath in sorted(pdir.glob('*.yaml')):
        meta, p_sel, _ = _parse_profile_file(fpath, project_root=MOBILE_MANIPULATOR_ROOT)
        row = dict(meta)
        row['selection'] = deepcopy(p_sel)
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# 3. 统一资源路径、场景工作区与单路径解析引擎
# ---------------------------------------------------------------------------

def _scene_geometry_digest(scene_obj: Any) -> tuple[int, str]:
    """计算场景静态碰撞几何的确定性 SHA-256 摘要（与 usd_collision_validator 一致）。"""
    from mobile_manipulator.scene.usd_collision_validator import build_static_fixture_shapes

    try:
        shapes = build_static_fixture_shapes(scene_obj)
    except Exception:
        shapes = []
    if shapes:
        payload = json.dumps(shapes, sort_keys=True, ensure_ascii=False)
        return len(shapes), hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]
    if hasattr(scene_obj, 'static_part_specs'):
        parts = [
            {
                'path': p[0],
                'size': [round(float(x), 6) for x in p[1]],
                'center': [round(float(x), 6) for x in p[2]],
                'role': str(p[3]),
            }
            for p in scene_obj.static_part_specs()
        ]
        payload = json.dumps(parts, sort_keys=True, ensure_ascii=False)
        return len(parts), hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]
    return 0, hashlib.sha256(b'[]').hexdigest()[:16]


def _scene_objects_digest(scene_obj: Any) -> tuple[int, str]:
    objs = getattr(scene_obj, 'objects', ())
    if not objs:
        return 0, hashlib.sha256(b'[]').hexdigest()[:16]
    rows = [
        {
            'name': getattr(o, 'name', None),
            'prim_path': getattr(o, 'prim_path', None),
            'shape': getattr(o, 'shape', None),
            'size': list(getattr(o, 'size', ())) if getattr(o, 'size', None) is not None else None,
            'usd_path': str(getattr(o, 'usd_path', None)) if getattr(o, 'usd_path', None) is not None else None,
        }
        for o in objs
    ]
    payload = json.dumps(rows, sort_keys=True, ensure_ascii=False)
    return len(rows), hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]


def _resolve_scene_and_workspace(
    scene: Any = None,
    mapping_workspace: Mapping[str, Any] | Any = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """解析可选场景配置与显式世界坐标建图工作区（严格校验场景类型、身份一致性与结构摘要）。"""
    from mobile_manipulator.scene.catalog import PUBLIC_SCENE_NAMES, get_formal_scene_cfg
    from mobile_manipulator.scene.constrained_shelf.config import ConstrainedShelfSceneCfg
    from mobile_manipulator.scene.open_table.config import OpenTableSceneCfg

    scene_summary: dict[str, Any] | None = None
    ws_dict: dict[str, Any] | None = None

    if scene is not None:
        if isinstance(scene, str):
            raw_name = scene.strip()
            if not raw_name:
                raise ModuleConfigError(
                    f'scene must be a non-empty public scene name in {PUBLIC_SCENE_NAMES}, got {scene!r}.'
                )
            try:
                scene_obj = get_formal_scene_cfg(raw_name)
            except ValueError as exc:
                raise ModuleConfigError(str(exc)) from exc
            scene_label = raw_name
        elif isinstance(scene, (OpenTableSceneCfg, ConstrainedShelfSceneCfg)):
            scene_obj = scene
            scene_label = scene.scene_id
        elif type(scene).__name__ in ('UnifiedShelfSceneCfg', 'TabletopSceneCfg', 'MultiObjectTableSceneCfg'):
            scene_obj = scene
            scene_label = getattr(scene_obj, 'scene_id', None) or getattr(scene_obj, 'rack_style', None) or type(scene_obj).__name__
        else:
            raise ModuleConfigError(
                f'scene must be None, a public scene name in {PUBLIC_SCENE_NAMES}, or a scene config object; '
                f'got {type(scene).__name__} ({scene!r}).'
            )

        if scene_obj is None:
            scene_summary = {
                'scene_id': 'empty',
                'scene_family': 'empty',
                'cfg_class': None,
                'has_structure': False,
                'n_static_parts': 0,
                'static_geometry_sha256': hashlib.sha256(b'[]').hexdigest()[:16],
                'n_objects': 0,
                'objects_sha16': hashlib.sha256(b'[]').hexdigest()[:16],
            }
        else:
            support_h = getattr(scene_obj, 'support_height_m', getattr(scene_obj, 'table_height', None))
            width_m = getattr(scene_obj, 'width_m', getattr(scene_obj, 'shelf_inner_width', getattr(scene_obj, 'table_width', None)))
            depth_m = getattr(scene_obj, 'depth_m', getattr(scene_obj, 'table_depth', None))
            front_x = getattr(scene_obj, 'front_edge_x_m', getattr(scene_obj, 'table_front_edge_x', None))
            center_y = getattr(scene_obj, 'center_y_m', getattr(scene_obj, 'table_center_y', 0.0))
            panel_t = getattr(scene_obj, 'panel_thickness_m', getattr(scene_obj, 'panel_thickness', None))
            post_w = getattr(scene_obj, 'post_width_m', getattr(scene_obj, 'post_width', None))
            clearance_m = getattr(scene_obj, 'clearance_m', getattr(scene_obj, 'shelf_clearance_m', None))
            n_parts, geom_sha = _scene_geometry_digest(scene_obj)
            n_objs, objs_sha = _scene_objects_digest(scene_obj)
            scene_summary = {
                'scene_id': str(scene_label),
                'scene_family': getattr(scene_obj, 'scene_family', getattr(scene_obj, 'rack_style', None)),
                'cfg_class': type(scene_obj).__name__,
                'rack_style': getattr(scene_obj, 'rack_style', None),
                'has_structure': True,
                'support_height_m': float(support_h) if support_h is not None else None,
                'width_m': float(width_m) if width_m is not None else None,
                'depth_m': float(depth_m) if depth_m is not None else None,
                'front_edge_x_m': float(front_x) if front_x is not None else None,
                'center_y_m': float(center_y) if center_y is not None else None,
                'panel_thickness_m': float(panel_t) if panel_t is not None else None,
                'post_width_m': float(post_w) if post_w is not None else None,
                'clearance_m': float(clearance_m) if clearance_m is not None else None,
                'include_side_walls': bool(getattr(scene_obj, 'include_side_walls', False)),
                'include_back_wall': bool(getattr(scene_obj, 'include_back_wall', False)),
                'include_ceiling': bool(getattr(scene_obj, 'include_ceiling', False)),
                'enable_indoor_lighting': bool(getattr(scene_obj, 'enable_indoor_lighting', False)),
                'enable_shelf_led_strip': bool(getattr(scene_obj, 'enable_shelf_led_strip', False)),
                'asset_pack': getattr(scene_obj, 'asset_pack', None),
                'default_target_name': getattr(scene_obj, 'default_target_name', None),
                'n_objects': n_objs,
                'objects_sha16': objs_sha,
                'n_static_parts': n_parts,
                'static_geometry_sha256': geom_sha,
            }
            if hasattr(scene_obj, 'mapping_workspace'):
                ws_obj = scene_obj.mapping_workspace()
                raw_derived = ws_obj.to_dict() if hasattr(ws_obj, 'to_dict') else dict(ws_obj)
            elif front_x is not None and depth_m is not None and support_h is not None and width_m is not None:
                from mobile_manipulator.scene.shared.workspace import derive_mapping_workspace_from_scene
                raw_derived = derive_mapping_workspace_from_scene(scene_obj, scene_id=str(scene_label)).to_dict()
            else:
                raw_derived = None
            if raw_derived is not None:
                sid = raw_derived.get('scene_id') or str(scene_label)
                ws_dict = {
                    'frame_id': str(raw_derived.get('frame_id', 'world')),
                    'grid_center_w': [float(v) for v in raw_derived['grid_center_w']],
                    'extent_meters_xyz': [float(v) for v in raw_derived['extent_meters_xyz']],
                    'source': str(raw_derived.get('source', f'derived_from_scene:{sid}')),
                    'label': f'scene_workspace:{sid}',
                    'origin': 'scene_derived',
                    'scene_id': sid,
                }

    if mapping_workspace is not None:
        if hasattr(mapping_workspace, 'to_dict'):
            raw_ws = mapping_workspace.to_dict()
        elif isinstance(mapping_workspace, Mapping):
            raw_ws = dict(mapping_workspace)
        else:
            raise ModuleConfigError(
                f'mapping_workspace must be MappingWorkspaceSpec or mapping, got {type(mapping_workspace).__name__}.'
            )
        frame_id = _check_str(raw_ws.get('frame_id', 'world'), 'mapping_workspace.frame_id', choices=('world',))
        center = _check_vec3_float(raw_ws.get('grid_center_w'), 'mapping_workspace.grid_center_w')
        extent = _check_vec3_float(raw_ws.get('extent_meters_xyz'), 'mapping_workspace.extent_meters_xyz', min_val=0.0, max_val=50.0, exclusive_min=True)
        raw_ws_sid = raw_ws.get('scene_id')
        if raw_ws_sid is not None:
            if not isinstance(raw_ws_sid, str) or not raw_ws_sid.strip():
                raise ModuleConfigError(
                    f'mapping_workspace.scene_id must be a non-empty string or None, got {raw_ws_sid!r}.'
                )
            ws_sid = raw_ws_sid.strip()
            if scene_summary is not None and ws_sid != scene_summary['scene_id']:
                raise ModuleConfigError(
                    f"mapping_workspace.scene_id={ws_sid!r} conflicts with bound scene.scene_id={scene_summary['scene_id']!r}."
                )
        else:
            ws_sid = scene_summary['scene_id'] if scene_summary is not None else None
        raw_src = str(raw_ws.get('source', 'explicit_mapping_workspace')).strip() or 'explicit_mapping_workspace'
        ws_label = raw_src if raw_src.startswith('explicit_mapping_workspace') else f'explicit_mapping_workspace:{raw_src}'
        ws_dict = {
            'frame_id': frame_id,
            'grid_center_w': center,
            'extent_meters_xyz': extent,
            'source': raw_src,
            'label': ws_label,
            'origin': 'explicit_mapping_workspace',
            'scene_id': ws_sid,
        }

    return scene_summary, ws_dict


def _resolve_category_resources(
    method_id: str,
    validated_params: Mapping[str, Any],
    param_sources: Mapping[str, str],
    project_root: Path,
) -> list[dict[str, Any]]:
    """对单个方法所有依赖资源执行一次绝对路径解析（doctor 与 create 严格共用本结果）。"""
    probe = _BACKEND_PROBES.get(method_id, {'imports': (), 'resources': (), 'env_name': 'unknown', 'requires_cuda': False})
    allowed = METHOD_ALLOWED_PARAMS.get(method_id, frozenset())
    out: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for res_key, default_rel in probe['resources']:
        is_param = res_key in allowed
        if is_param and validated_params.get(res_key) is not None:
            abs_path = str(Path(str(validated_params[res_key])).expanduser().resolve())
            src = str(param_sources.get(res_key, 'explicit_param'))
        else:
            abs_path = str((project_root / default_rel).resolve())
            src = 'default_under_project_root'
        out.append({
            'key': res_key,
            'path': abs_path,
            'source': src,
            'is_constructor_param': is_param,
        })
        seen_keys.add(res_key)
    for pk in sorted(_PATH_PARAM_KEYS):
        if pk not in seen_keys and validated_params.get(pk) is not None:
            out.append({
                'key': pk,
                'path': str(Path(str(validated_params[pk])).expanduser().resolve()),
                'source': str(param_sources.get(pk, 'explicit_param')),
                'is_constructor_param': True,
            })
    return out


def _stage_param_overrides_by_method(
    *,
    selection: Mapping[str, str],
    raw_overrides: Mapping[str, Any],
    location: str,
    project_root: Path,
) -> dict[str, dict[str, Any]]:
    """将扁平/嵌套参数覆盖解析为规范的 {method_id: validated_params}，先执行阶段 1 键名与类型校验。"""
    valid = _valid_configurable_map()
    staged_by_method: dict[str, dict[str, Any]] = {}

    for raw_key, raw_val in raw_overrides.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ModuleConfigError(f'{location}: override key must be a non-empty string, got {raw_key!r}.')
        key = raw_key.strip()
        if '.' in key:
            target, param_name = key.split('.', 1)
            target = target.strip()
            param_name = param_name.strip()
            if not target or not param_name or '.' in param_name:
                raise ModuleConfigError(f'{location}: invalid dotted param override {key!r}.')
            if target in _FACTORIES:
                mid = selection[target]
                if mid == 'none':
                    raise ModuleConfigError(
                        f'{location}: cannot set parameter {param_name!r} on disabled category {target}="none".'
                    )
            elif target in valid:
                mid = target
            else:
                raise ModuleConfigError(f'{location}: unknown target {target!r} in param override {key!r}.')
            staged_by_method.setdefault(mid, {})[param_name] = deepcopy(raw_val)
        else:
            if key in _FACTORIES:
                mid = selection[key]
                if mid == 'none' and raw_val:
                    raise ModuleConfigError(
                        f'{location}: cannot set parameters on disabled category {key}="none".'
                    )
                if mid == 'none':
                    continue
            elif key in valid:
                mid = key
            elif key == 'none':
                if raw_val:
                    raise ModuleConfigError(f'{location}: disabled method "none" accepts no parameters.')
                continue
            else:
                raise ModuleConfigError(f'{location}: unknown method/category {key!r} in param_overrides.')
            if not isinstance(raw_val, Mapping):
                raise ModuleConfigError(
                    f'{location}: param_overrides[{key!r}] must be a mapping, got {type(raw_val).__name__}.'
                )
            for pk, pv in raw_val.items():
                if not isinstance(pk, str) or not pk.strip():
                    raise ModuleConfigError(f'{location}: param key under {key!r} must be non-empty str.')
                staged_by_method.setdefault(mid, {})[pk.strip()] = deepcopy(pv)

    checked_by_method: dict[str, dict[str, Any]] = {}
    for mid, mparams in staged_by_method.items():
        cat = valid[mid]
        checked_by_method[mid] = validate_method_params(
            cat, mid, mparams,
            project_root=project_root,
            location=location,
            check_cross_field=False,
        )
    return checked_by_method


def _finalize_infrastructure(state: dict[str, Any]) -> 'Infrastructure':
    """唯一统一六层收敛与最终校验函数：严格按六层顺序重放原始分层，服务 load_infrastructure、with_overrides、CLI、doctor 与 create。"""
    root = Path(state['project_root'])
    valid = _valid_configurable_map()
    alg_defaults: dict[str, dict[str, Any]] = deepcopy(state['alg_defaults'])
    alg_sources: dict[str, str] = dict(state['alg_sources'])
    main_selection: dict[str, str] = dict(state['main_selection'])
    main_params: dict[str, dict[str, Any]] = deepcopy(state['main_params'])
    main_label: str = str(state['main_label'])
    profile_meta: dict[str, Any] | None = deepcopy(state['profile_meta'])
    profile_selection: dict[str, str] = dict(state.get('profile_selection') or {})
    profile_params: dict[str, dict[str, Any]] = deepcopy(state.get('profile_params') or {})
    exp_selection: dict[str, str] = dict(state.get('exp_selection') or {})
    exp_params: dict[str, dict[str, Any]] = deepcopy(state.get('exp_params') or {})
    caller_selection: dict[str, str] = dict(state.get('caller_selection') or {})
    caller_params: dict[str, dict[str, Any]] = deepcopy(state.get('caller_params') or {})
    cfg_loc = str(state.get('config_path') or '<config>')

    # 层 1：algorithm_defaults
    params_by_method: dict[str, dict[str, Any]] = deepcopy(alg_defaults)
    param_sources_by_method: dict[str, dict[str, str]] = {
        mid: {pk: alg_sources[mid] for pk in pdict}
        for mid, pdict in alg_defaults.items()
    }

    # 层 2：scene_workspace（自动推导 < 显式 mapping_workspace；切回 empty 时不写入，清除旧绑定）
    scene_spec, workspace_spec = _resolve_scene_and_workspace(
        scene=state.get('scene_raw'),
        mapping_workspace=state.get('mapping_workspace_raw'),
    )
    if workspace_spec is not None:
        ws_label = str(workspace_spec['label'])
        for map_mid in ('nvblox_torch_mapper', 'curobo_v2_mapper'):
            params_by_method.setdefault(map_mid, {})['grid_center_w'] = list(workspace_spec['grid_center_w'])
            params_by_method[map_mid]['extent_meters_xyz'] = list(workspace_spec['extent_meters_xyz'])
            param_sources_by_method.setdefault(map_mid, {})['grid_center_w'] = ws_label
            param_sources_by_method[map_mid]['extent_meters_xyz'] = ws_label

    # 层 3：main_config
    selection: dict[str, str] = dict(main_selection)
    method_sources: dict[str, str] = {cat: main_label for cat in _FACTORIES}
    for mid, checked in main_params.items():
        params_by_method.setdefault(mid, {}).update(deepcopy(checked))
        for pk in checked:
            param_sources_by_method.setdefault(mid, {})[pk] = main_label

    # 层 4：profile
    if profile_meta is not None:
        p_label = f"profile:{profile_meta['profile_id']}"
        for cat, mid in profile_selection.items():
            selection[cat] = mid
            method_sources[cat] = p_label
        for mid, checked in profile_params.items():
            params_by_method.setdefault(mid, {}).update(deepcopy(checked))
            for pk in checked:
                param_sources_by_method.setdefault(mid, {})[pk] = p_label

    # 层 5：experiment_overrides
    for cat, mid in exp_selection.items():
        selection[cat] = mid
        method_sources[cat] = 'experiment_overrides'
    for mid, checked in exp_params.items():
        params_by_method.setdefault(mid, {}).update(deepcopy(checked))
        for pk in checked:
            param_sources_by_method.setdefault(mid, {})[pk] = 'experiment_overrides'

    # 层 6：caller_overrides
    for cat, mid in caller_selection.items():
        selection[cat] = mid
        method_sources[cat] = 'caller_overrides'
    for mid, checked in caller_params.items():
        params_by_method.setdefault(mid, {}).update(deepcopy(checked))
        for pk in checked:
            param_sources_by_method.setdefault(mid, {})[pk] = 'caller_overrides'

    # 1) 对所有出现参数的方法（包含当前未选中方法！）执行完整的两阶段（含跨字段）最终校验
    validated_all_methods: dict[str, dict[str, Any]] = {}
    selected_methods_set = {selection[c] for c in _FACTORIES if selection[c] != 'none'}
    for mid in sorted(set(params_by_method.keys()) | selected_methods_set):
        if mid == 'none':
            continue
        cat = valid[mid]
        raw_p = params_by_method.get(mid, {})
        validated_all_methods[mid] = validate_method_params(
            cat, mid, raw_p,
            project_root=root,
            location=f'{cfg_loc}:{cat}',
            check_cross_field=True,
        )

    # 2) 构建 6 类最终配置段、单路径资源表、有效能力标签与主配置差异
    sections: dict[str, dict[str, Any]] = {}
    cat_prov: dict[str, dict[str, Any]] = {}
    overridden_from_main: dict[str, dict[str, Any]] = {}
    disabled_cats: list[str] = []
    effective_controlled_oracle = False
    effective_requires_gpu = False

    for cat in _FACTORIES:
        mid = _normalize_method_id(cat, selection[cat], location=f'{cfg_loc}:{cat}')
        validated = {} if mid == 'none' else deepcopy(validated_all_methods.get(mid, {}))
        key = 'prior' if cat == 'reachability' else 'method'
        sections[cat] = {key: mid, 'params': validated}

        p_srcs = {} if mid == 'none' else {
            pk: param_sources_by_method.get(mid, {}).get(pk, 'unknown') for pk in validated
        }
        resolved_resources = [] if mid == 'none' else _resolve_category_resources(mid, validated, p_srcs, root)
        resolved_paths = {entry['key']: entry['path'] for entry in resolved_resources}

        if mid == 'none':
            disabled_cats.append(cat)
        else:
            opt = get_option(mid)
            if not opt.online_safe:
                effective_controlled_oracle = True
            probe = _BACKEND_PROBES.get(mid, {})
            if bool(probe.get('requires_cuda', False)):
                effective_requires_gpu = True

        # 记录主配置与最终结果之间的选择/参数差异（尤其当 profile 覆盖主配置时显式可见）
        main_mid = main_selection.get(cat)
        diff_entry: dict[str, Any] = {}
        if main_mid is not None and main_mid != mid:
            diff_entry['main_method'] = main_mid
            diff_entry['final_method'] = mid
            diff_entry['overridden_by'] = method_sources.get(cat, 'unknown')
        elif main_mid == mid and mid != 'none':
            m_p = main_params.get(mid, {})
            changed_p = {}
            for pk, mv in m_p.items():
                if pk in validated and validated[pk] != mv:
                    changed_p[pk] = {
                        'main_value': mv,
                        'final_value': validated[pk],
                        'overridden_by': p_srcs.get(pk, 'unknown'),
                    }
            if changed_p:
                diff_entry['method'] = mid
                diff_entry['param_diffs'] = changed_p
        if diff_entry:
            overridden_from_main[cat] = diff_entry

        cat_prov[cat] = {
            'method': mid,
            'method_source': method_sources.get(cat, 'unknown'),
            'disabled': (mid == 'none'),
            'param_sources': p_srcs,
            'resolved_paths': resolved_paths,
            'resolved_resources': resolved_resources,
        }

    # 3) 记录已校验但当前未生效的方法参数（显式区分未生效与已生效）
    inactive_method_params: dict[str, dict[str, Any]] = {}
    for mid, vparams in sorted(validated_all_methods.items()):
        if mid in selected_methods_set or not vparams:
            continue
        p_srcs = {pk: param_sources_by_method.get(mid, {}).get(pk, 'unknown') for pk in vparams}
        default_p = alg_defaults.get(mid, {})
        non_default_keys = {
            pk for pk, pv in vparams.items()
            if pk not in default_p or default_p[pk] != pv or not str(p_srcs.get(pk, '')).startswith('algorithms/')
        }
        if non_default_keys:
            inactive_method_params[mid] = {
                'category': valid[mid],
                'active': False,
                'params': {pk: vparams[pk] for pk in sorted(non_default_keys)},
                'param_sources': {pk: p_srcs[pk] for pk in sorted(non_default_keys)},
            }

    # 4) 有效建图工作区摘要
    effective_mapping_workspace: dict[str, Any]
    map_mid = selection['mapping']
    if map_mid == 'none':
        effective_mapping_workspace = {
            'enabled': False,
            'method': 'none',
            'frame_id': 'world',
            'grid_center_w': None,
            'extent_meters_xyz': None,
            'source': 'mapping_disabled',
            'scene_id': (scene_spec or {}).get('scene_id'),
        }
    else:
        mp = sections['mapping']['params']
        mp_src = cat_prov['mapping']['param_sources']
        effective_mapping_workspace = {
            'enabled': True,
            'method': map_mid,
            'frame_id': (workspace_spec or {}).get('frame_id', 'world'),
            'grid_center_w': mp.get('grid_center_w'),
            'extent_meters_xyz': mp.get('extent_meters_xyz'),
            'grid_center_source': mp_src.get('grid_center_w', 'backend_default'),
            'extent_source': mp_src.get('extent_meters_xyz', 'backend_default'),
            'scene_id': (workspace_spec or {}).get('scene_id', (scene_spec or {}).get('scene_id')),
        }

    prov = {
        'precedence_order': list(CONFIG_PRECEDENCE_ORDER),
        'config_path': state.get('config_path'),
        'algorithms_dir': state.get('algorithms_dir'),
        'profiles_dir': state.get('profiles_dir'),
        'profile': profile_meta,
        'project_root': str(root),
        'requires_gpu': effective_requires_gpu,
        'controlled_oracle': effective_controlled_oracle,
        'online_autonomous_eligible': False,
        'eligible_for_physical_submission': False,
        'disabled_categories': disabled_cats,
        'overridden_from_main': overridden_from_main,
        'inactive_method_params': inactive_method_params,
        'scene': scene_spec,
        'mapping_workspace': effective_mapping_workspace,
        'categories': cat_prov,
    }

    frozen_state = deepcopy(state)
    frozen_state['selection'] = selection
    return Infrastructure(sections, prov, root, frozen_state)


# ---------------------------------------------------------------------------
# 4. Infrastructure 主容器：按需构造、来源溯源、单路径覆盖与纯 CPU 体检
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Infrastructure:
    """保存一次已校验的基础设施配置；各进程按需构造单个模块并记录完整来源溯源。"""

    _sections: dict[str, dict[str, Any]]
    _provenance: dict[str, Any]
    _project_root: Path = MOBILE_MANIPULATOR_ROOT
    _state: dict[str, Any] | None = None

    def section(self, category: str) -> dict[str, Any]:
        """返回可直接传入现有 run_configured_pipeline 的独立配置段副本。"""
        if category not in self._sections:
            raise ModuleConfigError(f'Unknown infrastructure category: {category!r}')
        return deepcopy(self._sections[category])

    def resolved_config(self) -> dict[str, dict[str, Any]]:
        return deepcopy(self._sections)

    def provenance(self) -> dict[str, Any]:
        """返回每个方法选择、参数键、覆盖层、主配置差异与资源绝对路径的完整溯源记录。"""
        return deepcopy(self._provenance)

    def selected_method(self, category: str) -> str:
        spec = self.section(category)
        key = 'prior' if category == 'reachability' else 'method'
        return str(spec[key])

    def is_disabled(self, category: str) -> bool:
        return self.selected_method(category) == 'none'

    @property
    def controlled_oracle(self) -> bool:
        return bool(self._provenance.get('controlled_oracle', False))

    @property
    def requires_gpu(self) -> bool:
        return bool(self._provenance.get('requires_gpu', False))

    @staticmethod
    def list_available_methods(category: str | None = None) -> dict[str, list[str]]:
        """列出每个可配置类别允许选择的方法 ID（含显式可禁用类别的 none）。"""
        valid = _valid_configurable_map()
        cats = [category] if category is not None else list(_FACTORIES.keys())
        out: dict[str, list[str]] = {}
        for cat in cats:
            if cat not in _FACTORIES:
                raise ModuleConfigError(f'Unknown infrastructure category: {cat!r}')
            methods = sorted(k for k, v in valid.items() if v == cat)
            if cat in _DISABLEABLE_CATEGORIES:
                methods.append('none')
            out[cat] = methods
        return out

    def with_overrides(
        self,
        *,
        overrides: Mapping[str, str] | None = None,
        param_overrides: Mapping[str, Any] | None = None,
        scene: Any = _UNSET,
        mapping_workspace: Any = _UNSET,
    ) -> 'Infrastructure':
        """基于原始分层状态派生新配置：与直接调用 load_infrastructure 共享同一六层重放逻辑。"""
        if self._state is None:
            raise ModuleConfigError('Infrastructure instance is missing internal state snapshot.')
        next_state = deepcopy(self._state)
        root = Path(next_state['project_root'])

        if scene is not _UNSET:
            next_state['scene_raw'] = scene
            if mapping_workspace is _UNSET:
                # 切换或清空场景时清除旧的显式工作区绑定，防止跨场景静默沿用
                next_state['mapping_workspace_raw'] = None
        if mapping_workspace is not _UNSET:
            next_state['mapping_workspace_raw'] = mapping_workspace

        # 当前生效的 selection 用于解析本次点号路径（如 mapping.grid_center_w）绑定的目标方法 ID
        effective_sel = dict(next_state['selection'])
        if overrides is not None:
            if not isinstance(overrides, Mapping):
                raise ModuleConfigError('overrides must be a mapping of category -> method_id.')
            for cat, method in overrides.items():
                if cat not in _FACTORIES:
                    raise ModuleConfigError(f'caller_overrides: unknown category {cat!r}.')
                norm_mid = _normalize_method_id(cat, method, location='caller_overrides')
                next_state['caller_selection'][cat] = norm_mid
                effective_sel[cat] = norm_mid

        if param_overrides is not None:
            if not isinstance(param_overrides, Mapping):
                raise ModuleConfigError('param_overrides must be a mapping.')
            staged = _stage_param_overrides_by_method(
                selection=effective_sel,
                raw_overrides=param_overrides,
                location='caller_overrides',
                project_root=root,
            )
            for mid, checked in staged.items():
                next_state['caller_params'].setdefault(mid, {}).update(checked)

        return _finalize_infrastructure(next_state)

    def resolved_factory_kwargs(self, category: str) -> dict[str, Any]:
        """返回 create(category) 实际传递的精确构造参数（含单路径解析后的绝对资源路径）。"""
        spec = self.section(category)
        key = 'prior' if category == 'reachability' else 'method'
        method = str(spec[key])
        if method == 'none':
            return {}
        call_kwargs = dict(spec['params'])
        cat_prov = self._provenance['categories'][category]
        for entry in cat_prov.get('resolved_resources', ()):
            if entry.get('is_constructor_param') and entry['key'] not in call_kwargs:
                call_kwargs[entry['key']] = entry['path']
        return call_kwargs

    def create(self, category: str, *, allow_disabled: bool = False) -> Any:
        """按需构造单个选定模块，使用与 doctor 完全一致的单次解析资源绝对路径。"""
        spec = self.section(category)
        key = 'prior' if category == 'reachability' else 'method'
        method = str(spec[key])
        if method == 'none':
            if category == 'reachability' or allow_disabled:
                return None
            raise ModuleConfigError(
                f"Infrastructure category {category!r} is explicitly disabled ('none'); "
                "refusing to silently invoke a disabled module. Select a valid backend or pass allow_disabled=True."
            )
        call_kwargs = self.resolved_factory_kwargs(category)
        module, factory = _FACTORIES[category]
        create_fn = getattr(import_module('mobile_manipulator.' + module), factory)
        return create_fn(method, **call_kwargs)

    def inspect_health(self) -> dict[str, Any]:
        """纯 CPU 轻量配置与环境体检：严格区分可解析、依赖可用、资源存在与运行验证等级。"""
        categories_report: dict[str, dict[str, Any]] = {}
        dedicated_envs: dict[str, list[str]] = {}
        any_controlled_oracle = self.controlled_oracle
        any_requires_gpu = self.requires_gpu
        unverified_or_isolated: list[dict[str, str]] = []

        for cat in _FACTORIES:
            spec = self.section(cat)
            key = 'prior' if cat == 'reachability' else 'method'
            mid = str(spec[key])
            probe = _BACKEND_PROBES.get(mid, {'imports': (), 'resources': (), 'env_name': 'unknown', 'requires_cuda': False})
            cat_prov = self._provenance['categories'][cat]

            if mid == 'none':
                categories_report[cat] = {
                    'method': 'none',
                    'config_valid': True,
                    'disabled': True,
                    'dependencies_available': True,
                    'resources_available': True,
                    'backend_available': False,
                    'runtime_verified': False,
                    'missing_dependencies': [],
                    'missing_resources': [],
                    'resolved_resources': [],
                    'env_name': 'disabled',
                    'requires_cuda': False,
                    'verification_status': 'disabled',
                    'online_safe': True,
                    'limitations_zh': '当前配置显式禁用该类别；调用 create() 将被拒绝（reachability 返回 None）。',
                }
                continue

            opt = get_option(mid)
            if not opt.online_safe:
                any_controlled_oracle = True
            if bool(probe['requires_cuda']):
                any_requires_gpu = True

            missing_deps = [mod for mod in probe['imports'] if importlib.util.find_spec(mod) is None]
            resolved_res_checked: list[dict[str, Any]] = []
            missing_res: list[str] = []
            for entry in cat_prov.get('resolved_resources', ()):
                p_exists = Path(entry['path']).exists()
                resolved_res_checked.append({**entry, 'exists': p_exists})
                if not p_exists:
                    missing_res.append(entry['path'])

            env_name = str(probe['env_name'])
            if env_name not in ('base_cpu', 'disabled', 'unknown'):
                dedicated_envs.setdefault(env_name, []).append(f'{cat}:{mid}')
                unverified_or_isolated.append({
                    'category': cat,
                    'method': mid,
                    'reason': f'requires_isolated_env:{env_name}',
                    'verification_status': opt.verification_status,
                })
            elif opt.verification_status in ('unverified', 'verified_historical'):
                unverified_or_isolated.append({
                    'category': cat,
                    'method': mid,
                    'reason': f'verification_status:{opt.verification_status}',
                    'verification_status': opt.verification_status,
                })

            deps_ok = (len(missing_deps) == 0)
            res_ok = (len(missing_res) == 0)
            available = (deps_ok and res_ok)
            runtime_verified = opt.verification_status in ('verified_base_env', 'verified_dedicated_env')
            categories_report[cat] = {
                'method': mid,
                'config_valid': True,
                'disabled': False,
                'dependencies_available': deps_ok,
                'resources_available': res_ok,
                'backend_available': available,
                'runtime_verified': runtime_verified,
                'missing_dependencies': missing_deps,
                'missing_resources': missing_res,
                'resolved_resources': resolved_res_checked,
                'env_name': env_name,
                'requires_cuda': bool(probe['requires_cuda']),
                'verification_status': opt.verification_status,
                'online_safe': bool(opt.online_safe),
                'limitations_zh': opt.limitations_zh,
            }

        cross_env_warnings: list[str] = []
        if len(dedicated_envs) > 1:
            cross_env_warnings.append(
                'Selected backends span multiple isolated Conda environments '
                f'({dict(sorted(dedicated_envs.items()))}) and cannot be constructed in a single Python process.'
            )
        if any_controlled_oracle:
            cross_env_warnings.append(
                'Configuration uses a controlled/oracle module (online_safe=False) and must NOT be reported '
                'as real-network autonomous grasping.'
            )

        return {
            'config_valid': True,
            'project_root': str(self._project_root),
            'profile_id': (self._provenance.get('profile') or {}).get('profile_id'),
            'requires_gpu': any_requires_gpu,
            'controlled_oracle': any_controlled_oracle,
            'online_autonomous_eligible': False,
            'eligible_for_physical_submission': False,
            'all_enabled_backends_available_in_current_env': all(
                row['backend_available'] for row in categories_report.values() if not row['disabled']
            ),
            'overridden_from_main': deepcopy(self._provenance.get('overridden_from_main', {})),
            'inactive_method_params': deepcopy(self._provenance.get('inactive_method_params', {})),
            'scene': deepcopy(self._provenance.get('scene')),
            'mapping_workspace': deepcopy(self._provenance.get('mapping_workspace')),
            'isolated_or_unverified_capabilities': unverified_or_isolated,
            'cross_env_isolation_warnings': cross_env_warnings,
            'categories': categories_report,
        }

    def summary(self) -> dict[str, Any]:
        """纯 CPU 最终配置综合摘要（用于运行前打印、审计存档与导师核对）。"""
        health = self.inspect_health()
        prov = self.provenance()
        cfg = self.resolved_config()
        rows: dict[str, Any] = {}
        for cat in _FACTORIES:
            c_cfg = cfg[cat]
            c_prov = prov['categories'][cat]
            c_hlth = health['categories'][cat]
            rows[cat] = {
                'method': c_prov['method'],
                'method_source': c_prov['method_source'],
                'params': c_cfg['params'],
                'param_sources': c_prov['param_sources'],
                'resolved_resources': c_hlth['resolved_resources'],
                'env_name': c_hlth['env_name'],
                'requires_cuda': c_hlth['requires_cuda'],
                'config_valid': c_hlth['config_valid'],
                'dependencies_available': c_hlth['dependencies_available'],
                'resources_available': c_hlth['resources_available'],
                'backend_available': c_hlth['backend_available'],
                'runtime_verified': c_hlth['runtime_verified'],
                'verification_status': c_hlth['verification_status'],
            }
        return {
            'config_path': prov['config_path'],
            'project_root': prov['project_root'],
            'profile_id': (prov.get('profile') or {}).get('profile_id'),
            'requires_gpu': health['requires_gpu'],
            'controlled_oracle': health['controlled_oracle'],
            'online_autonomous_eligible': False,
            'eligible_for_physical_submission': False,
            'overridden_from_main': prov['overridden_from_main'],
            'inactive_method_params': prov['inactive_method_params'],
            'scene': prov['scene'],
            'mapping_workspace': prov['mapping_workspace'],
            'cross_env_isolation_warnings': health['cross_env_isolation_warnings'],
            'categories': rows,
            'consumers_note': deepcopy(INFRASTRUCTURE_CONSUMERS_NOTE),
        }

    def render_summary(self) -> str:
        """渲染人类可读的最终配置摘要（不导入任何 GPU / 仿真依赖）。"""
        s = self.summary()
        lines = [
            '=== Infrastructure Resolved Summary (CPU Offline) ===',
            f"Config Path   : {s['config_path']}",
            f"Project Root  : {s['project_root']}",
            f"Profile       : {s['profile_id'] or '(none / main_config)'}",
            f"Effective Flags: requires_gpu={s['requires_gpu']}, controlled_oracle={s['controlled_oracle']}, "
            f"eligible_for_physical_submission={s['eligible_for_physical_submission']}",
        ]
        if s['overridden_from_main']:
            lines.append('--- Overridden from main_config ---')
            for cat, diff in s['overridden_from_main'].items():
                if 'main_method' in diff:
                    lines.append(
                        f"  * {cat}: main={diff['main_method']} -> final={diff['final_method']} (by {diff['overridden_by']})"
                    )
                elif 'param_diffs' in diff:
                    for pk, pd in diff['param_diffs'].items():
                        lines.append(
                            f"  * {cat}.{pk}: main={pd['main_value']!r} -> final={pd['final_value']!r} (by {pd['overridden_by']})"
                        )
        lines.append('--- Categories ---')
        for cat, row in s['categories'].items():
            lines.append(
                f"  [{cat:<16s}] {row['method']:<24s} (src={row['method_source']}, env={row['env_name']}, "
                f"gpu={row['requires_cuda']}, deps={row['dependencies_available']}, res={row['resources_available']}, "
                f"ver={row['verification_status']})"
            )
            if row['params']:
                p_items = [f"{k}={v!r} [{row['param_sources'].get(k, '?')}]" for k, v in row['params'].items()]
                lines.append(f"      params   : {', '.join(p_items)}")
            if row['resolved_resources']:
                for rr in row['resolved_resources']:
                    st = 'OK' if rr['exists'] else 'MISSING'
                    lines.append(f"      resource : {rr['key']}={rr['path']} [{st}, {rr['source']}]")
        if s['scene'] is not None:
            lines.append(f"--- Scene Geometry ---: {s['scene']}")
        lines.append(f"--- Mapping Workspace ---: {s['mapping_workspace']}")
        if s['inactive_method_params']:
            lines.append('--- Inactive (Non-Selected) Validated Params ---')
            for mid, info in s['inactive_method_params'].items():
                lines.append(f"  * {mid} ({info['category']}, active=False): {info['params']}")
        if s['cross_env_isolation_warnings']:
            lines.append('--- Warnings ---')
            for w in s['cross_env_isolation_warnings']:
                lines.append(f'  ! {w}')
        return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------
# 5. 统一分层解析入口
# ---------------------------------------------------------------------------

def load_infrastructure(
    config: str | Path = DEFAULT_CONFIG,
    *,
    profile: str | Path | None = None,
    scene: Any = None,
    mapping_workspace: Mapping[str, Any] | Any = None,
    experiment_overrides: Mapping[str, Any] | None = None,
    overrides: Mapping[str, str] | None = None,
    param_overrides: Mapping[str, Any] | None = None,
    project_root: str | Path | None = None,
    algorithms_dir: str | Path | None = None,
    profiles_dir: str | Path | None = None,
    legacy_single_file_only: bool = False,
) -> Infrastructure:
    """分层加载并严格校验基础设施配置。加载配置不初始化网络、仿真或 GPU。"""
    root = Path(project_root).expanduser().resolve() if project_root is not None else MOBILE_MANIPULATOR_ROOT
    if legacy_single_file_only and algorithms_dir is not None:
        raise ModuleConfigError('Cannot combine legacy_single_file_only=True with explicit algorithms_dir.')
    alg_dir = Path(algorithms_dir).expanduser().resolve() if algorithms_dir is not None else ALGORITHMS_CONFIG_DIR
    prof_dir = Path(profiles_dir).expanduser().resolve() if profiles_dir is not None else PROFILES_CONFIG_DIR
    if profiles_dir is not None and not prof_dir.is_dir():
        raise ModuleConfigError(f'Profiles config directory not found: {prof_dir}.')

    # 层 1：公共方法参数默认值（config/algorithms/*.yaml；显式错误目录或分文件缺失立即报错）
    alg_defaults, alg_sources = _load_algorithm_defaults(
        alg_dir,
        project_root=root,
        legacy_single_file_only=legacy_single_file_only,
    )

    # 层 3（预解析）：主配置选择与显式参数（兼容旧单文件 selection + params 格式）
    cfg_path = Path(config).expanduser()
    if not cfg_path.is_absolute() and not cfg_path.exists():
        cand = root / cfg_path
        if cand.exists():
            cfg_path = cand
    try:
        data = load_strict_mapping_file(cfg_path)
    except ConfigurationError as exc:
        raise ModuleConfigError(str(exc)) from exc

    allowed_top = {'selection', 'params', 'profile'}
    unknown_top = set(data.keys()) - allowed_top
    if unknown_top:
        raise ModuleConfigError(
            f'{cfg_path}: unexpected top-level keys {sorted(unknown_top)}; allowed: {sorted(allowed_top)}.'
        )
    choices = data.get('selection')
    if not isinstance(choices, dict) or set(choices.keys()) != set(_FACTORIES.keys()):
        raise ModuleConfigError(f'{cfg_path}: selection requires exactly {list(_FACTORIES)}.')
    main_params_raw = data.get('params', {})
    if main_params_raw is None:
        main_params_raw = {}
    if not isinstance(main_params_raw, dict):
        raise ModuleConfigError(f'{cfg_path}: params must be a mapping by method ID.')

    valid = _valid_configurable_map()
    main_selection: dict[str, str] = {}
    main_label = f'main_config:{cfg_path.name}'
    for cat in _FACTORIES:
        main_selection[cat] = _normalize_method_id(cat, choices[cat], location=str(cfg_path))
    running_selection = dict(main_selection)

    main_params_checked: dict[str, dict[str, Any]] = {}
    for mid, mparams in main_params_raw.items():
        if mid in ('none', 'disabled'):
            if mparams:
                raise ModuleConfigError(f'{cfg_path}: invalid params section for {mid!r}')
            continue
        if mid not in valid or not isinstance(mparams, dict):
            raise ModuleConfigError(f'{cfg_path}: invalid params section for {mid!r}')
        main_params_checked[mid] = validate_method_params(
            valid[mid], mid, mparams,
            project_root=root,
            location=str(cfg_path),
            check_cross_field=False,
        )

    # 层 4（预解析）：可选 profile 覆盖（命令行/调用方显式 profile 优先于主配置内置 profile 字段）
    active_profile_ref = profile if profile is not None else data.get('profile')
    profile_meta: dict[str, Any] | None = None
    profile_selection: dict[str, str] = {}
    profile_params: dict[str, dict[str, Any]] = {}
    if active_profile_ref is not None:
        p_path = _resolve_profile_path(active_profile_ref, profiles_dir=prof_dir)
        profile_meta, profile_selection, profile_params = _parse_profile_file(p_path, project_root=root)
        running_selection.update(profile_selection)

    # 层 5（预解析）：实验显式覆盖（支持 {'selection': {...}, 'params': {...}} 或扁平 {category: method}）
    exp_selection: dict[str, str] = {}
    exp_params_checked: dict[str, dict[str, Any]] = {}
    if experiment_overrides:
        if not isinstance(experiment_overrides, Mapping):
            raise ModuleConfigError('experiment_overrides must be a mapping.')
        if 'selection' in experiment_overrides or 'params' in experiment_overrides:
            unk_e = set(experiment_overrides.keys()) - {'selection', 'params'}
            if unk_e:
                raise ModuleConfigError(f'experiment_overrides: unknown keys {sorted(unk_e)}.')
            exp_sel = experiment_overrides.get('selection') or {}
            if not isinstance(exp_sel, Mapping):
                raise ModuleConfigError('experiment_overrides.selection must be a mapping.')
            for cat, mid in exp_sel.items():
                if cat not in _FACTORIES:
                    raise ModuleConfigError(f'experiment_overrides: unknown category {cat!r}.')
                norm_mid = _normalize_method_id(cat, mid, location='experiment_overrides')
                exp_selection[cat] = norm_mid
                running_selection[cat] = norm_mid
            exp_params_raw = experiment_overrides.get('params') or {}
            if not isinstance(exp_params_raw, Mapping):
                raise ModuleConfigError('experiment_overrides.params must be a mapping.')
            exp_params_checked = _stage_param_overrides_by_method(
                selection=running_selection,
                raw_overrides=exp_params_raw,
                location='experiment_overrides',
                project_root=root,
            )
        else:
            for cat, mid in experiment_overrides.items():
                if cat not in _FACTORIES:
                    raise ModuleConfigError(f'experiment_overrides: unknown category {cat!r}.')
                norm_mid = _normalize_method_id(cat, mid, location='experiment_overrides')
                exp_selection[cat] = norm_mid
                running_selection[cat] = norm_mid

    # 层 6（预解析）：CLI / 调用方显式覆盖
    caller_selection: dict[str, str] = {}
    if overrides:
        if not isinstance(overrides, Mapping):
            raise ModuleConfigError('overrides must be a mapping of category -> method_id.')
        for cat, mid in overrides.items():
            if cat not in _FACTORIES:
                raise ModuleConfigError(f'caller_overrides: unknown category {cat!r}.')
            norm_mid = _normalize_method_id(cat, mid, location='caller_overrides')
            caller_selection[cat] = norm_mid
            running_selection[cat] = norm_mid

    caller_params_checked: dict[str, dict[str, Any]] = {}
    if param_overrides:
        if not isinstance(param_overrides, Mapping):
            raise ModuleConfigError('param_overrides must be a mapping.')
        caller_params_checked = _stage_param_overrides_by_method(
            selection=running_selection,
            raw_overrides=param_overrides,
            location='caller_overrides',
            project_root=root,
        )

    state = {
        'config_path': str(cfg_path.resolve()) if cfg_path.exists() else str(cfg_path),
        'algorithms_dir': str(alg_dir),
        'profiles_dir': str(prof_dir),
        'project_root': str(root),
        'alg_defaults': alg_defaults,
        'alg_sources': alg_sources,
        'scene_raw': scene,
        'mapping_workspace_raw': mapping_workspace,
        'main_selection': main_selection,
        'main_params': main_params_checked,
        'main_label': main_label,
        'profile_meta': profile_meta,
        'profile_selection': profile_selection,
        'profile_params': profile_params,
        'exp_selection': exp_selection,
        'exp_params': exp_params_checked,
        'caller_selection': caller_selection,
        'caller_params': caller_params_checked,
        'selection': running_selection,
    }
    return _finalize_infrastructure(state)


__all__ = [
    'CONFIG_PRECEDENCE_ORDER',
    'DEFAULT_CONFIG',
    'INFRASTRUCTURE_CONSUMERS_NOTE',
    'Infrastructure',
    'METHOD_ALLOWED_PARAMS',
    'list_profiles',
    'load_infrastructure',
    'validate_method_params',
]
