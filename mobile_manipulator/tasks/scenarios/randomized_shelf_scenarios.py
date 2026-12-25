"""可复现随机货架开发场景生成器（独立于冻结的 Exp04 v0.1 20 任务及封存的 H1–H4）。

设计原则与公平性红线：
1. 支持内置资产（exp04_rack35）、YCB 真实扫描资产（exp04_rack35_ycb）及混合资产（exp04_rack35_mixed）；
2. 明确固定随机种子、参数区间与资产版本签名，支持完整 JSON 序列化与复现加载；
3. 仅依据**事前纯几何与观测基础合法性**进行离线剔除（物体重叠、穿透货架、底盘初始碰撞、
   初始腕部视点无安全 IK、目标中心超出首视点视锥），**严禁依据 B5 / B3 或任何策略输赢筛选场景**，
   自然保留简单、中等、困难及预算内可能无解的场景分布；
4. 明确记录每个生成尝试的剔除原因统计，并预留按物体实例（target_instance）、布局家族（layout_family）
   与扰动种子（seed_group）隔离开发/验证/测试数据的元数据字段（严格隔离，严禁传入在线策略）。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from mobile_manipulator.assets.ycb_registry import YCB_GRASP_TARGET_IDS, load_ycb_manifest
from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
from mobile_manipulator.perception.multiview_fusion import MultiViewSceneFusion
from mobile_manipulator.perception.task_frame import IdealSimBasePoseProvider, TaskFrame
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_static_fixture_shapes,
)
from mobile_manipulator.tasks.mobile_active_actions import (
    VIEWPOINT_NAMES,
    resolve_safe_viewpoints,
)
from mobile_manipulator.tasks.scenarios.shelf_scenarios import ShelfScenarioSpec


@dataclass(frozen=True)
class RandomShelfGenConfig:
    """可复现随机货架场景生成参数范围（SI 单位）。"""
    scene_name: str = 'exp04_rack35_ycb'
    seed: int = 20261217
    num_scenarios: int = 40
    max_attempts: int = 800
    # 目标位置与朝向范围（货架内部 X∈[0.90,1.35], Y∈[-0.48,+0.48]）
    target_depth_range_m: tuple[float, float] = (0.10, 0.27)
    target_y_range_m: tuple[float, float] = (-0.34, 0.34)
    target_yaw_range_deg: tuple[float, float] = (-75.0, 75.0)
    # 邻物数量与放置模式
    num_neighbors_range: tuple[int, int] = (1, 4)
    min_object_gap_m: float = 0.018
    wall_margin_m: float = 0.025
    front_edge_margin_m: float = 0.035
    ceiling_margin_m: float = 0.025
    # 初始底盘站位与首视点范围
    base_x_range_m: tuple[float, float] = (0.24, 0.40)
    base_y_range_m: tuple[float, float] = (-0.12, 0.12)
    base_yaw_range_deg: tuple[float, float] = (-8.0, 8.0)
    init_view_pool: tuple[str, ...] = ('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique')
    # 可选限定目标池（None 时自动选择场景中适合作为抓取目标的物体）
    target_pool: tuple[str, ...] | None = None
    neighbor_pool: tuple[str, ...] | None = None
    # 目标类别唯一性约束：True 时严格禁止采样与目标同语义类别的邻物（符合当前单目标类别任务边界）
    enforce_unique_target_class: bool = True
    dataset_split: str = 'dev_random_v02_single_class'


@dataclass(frozen=True)
class RandomScenarioMeta:
    """[仅限离线建场/划分/统计，严禁在线读取] 随机场景元数据与数据隔离键。"""
    index: int
    scenario_id: str
    scene_name: str
    asset_version: str
    seed: int
    attempt_idx: int
    target_object: str
    target_class: str
    num_neighbors: int
    layout_family: str          # e.g. 'clutter_sparse' | 'clutter_mid' | 'clutter_dense' + 'front_occ' | 'flank_gate'
    instance_split_key: str     # 按目标实例隔离键
    seed_group: str             # 按随机种子组隔离键
    target_depth_m: float
    target_y_m: float
    target_yaw_deg: float
    min_neighbor_gap_mm: float
    min_finger_flank_gap_mm: float | None
    has_front_occluder: bool
    has_extract_gate_neighbor: bool
    init_view_name: str
    projected_uv_px: tuple[float, float]
    # 标注：本集为开发诊断集，非最终独立测试集
    dataset_split: str = 'dev_random_v01'
    # 单目标类别审计字段（用于区分符合任务边界的 single_instance 与历史 multi_instance 场景）
    same_class_neighbors: tuple[str, ...] = ()
    target_class_multiplicity: str = 'single_instance'


def check_scenario_target_class_uniqueness(
    spec: ShelfScenarioSpec,
    obj_by_name: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """检查场景内与 target_object 同语义类别的邻物列表；返回 (是否单实例唯一, 同类邻物名列表)。"""
    if obj_by_name is None:
        cfg = get_scene_cfg(spec.scene_name)
        obj_by_name = {o.name: o for o in cfg.objects}
    t_spec = obj_by_name[spec.target_object]
    t_cls = str(t_spec.resolved_semantic_class).strip().lower()
    same_cls = [
        nm for nm in spec.active_objects
        if nm != spec.target_object
        and nm in obj_by_name
        and str(obj_by_name[nm].resolved_semantic_class).strip().lower() == t_cls
    ]
    return (len(same_cls) == 0), same_cls


def _footprint_radius_xy(spec) -> float:
    if spec.shape == 'cylinder':
        return 0.5 * float(spec.size[0])
    return 0.5 * math.hypot(float(spec.size[0]), float(spec.size[1]))


def _rotated_xy_half_extents(spec, yaw_deg: float) -> tuple[float, float]:
    if spec.shape == 'cylinder':
        r = 0.5 * float(spec.size[0])
        return r, r
    hx, hy = 0.5 * float(spec.size[0]), 0.5 * float(spec.size[1])
    c = abs(math.cos(math.radians(float(yaw_deg))))
    s = abs(math.sin(math.radians(float(yaw_deg))))
    return hx * c + hy * s, hx * s + hy * c


def _pair_xy_clearance_m(spec1, x1: float, y1: float, yaw1: float, spec2, x2: float, y2: float, yaw2: float) -> float:
    """快速保守 2D 水平净空估计（m，正值保证绝无 XY 重叠）。"""
    r1 = _footprint_radius_xy(spec1)
    r2 = _footprint_radius_xy(spec2)
    d_circ = math.hypot(x1 - x2, y1 - y2) - (r1 + r2)
    if d_circ >= 0.0:
        return d_circ
    # 对矩形盒再用旋转外接 AABB 净空检查（避免过度排斥窄长盒子）
    hx1, hy1 = _rotated_xy_half_extents(spec1, yaw1)
    hx2, hy2 = _rotated_xy_half_extents(spec2, yaw2)
    dx = abs(x1 - x2) - (hx1 + hx2)
    dy = abs(y1 - y2) - (hy1 + hy2)
    return max(dx, dy)


def _check_init_view_and_fov(
    cfg,
    base_pose: tuple[float, float, float],
    target_center_w: np.ndarray,
    view_name: str,
    *,
    planner: GraspPlanner6D,
    static_val: UsdCollisionValidator,
    static_shapes: list[dict],
    q_home: np.ndarray,
) -> tuple[bool, str, tuple[float, float]]:
    """纯 CPU 复用 resolve_safe_viewpoints 检查初始腕部视点无碰 IK 与目标中心是否在 640x480 视锥安全区内。"""
    pp = IdealSimBasePoseProvider(static_base_pose_world=base_pose, task_frame=TaskFrame.identity())
    fusion = MultiViewSceneFusion(
        pose_provider=pp,
        static_fixture_shapes=static_shapes,
        floor_z_m=cfg.shelf_floor_height,
        shelf_clearance_m=cfg.shelf_clearance_m,
        shelf_front_edge_x=cfg.shelf_front_edge_x,
    )
    vps = resolve_safe_viewpoints(
        fusion,
        q_cur=q_home,
        planner=planner,
        online_validator=static_val,
        est_center_task=None,  # 不泄漏精确目标坐标：按标准无先验首视点检查目标是否自然落入视野
        view_names=(view_name,),
        prefer_canonical_at_init=True,
    )
    if not vps:
        return False, 'viewpoint_ik_or_collision_failed', (-1.0, -1.0)
    T_w_opt = np.asarray(vps[0].T_task_optical, dtype=np.float64)
    T_opt_w = np.linalg.inv(T_w_opt)
    p_opt = T_opt_w[:3, :3] @ target_center_w + T_opt_w[:3, 3]
    if float(p_opt[2]) <= 0.18 or float(p_opt[2]) >= 1.80:
        return False, 'target_depth_out_of_range', (-1.0, -1.0)
    cam_cfg = get_wrist_camera_config(REAL_INTRINSICS)
    K = np.asarray(cam_cfg.requested_intrinsics, dtype=np.float64).reshape(3, 3)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    u = float(fx * (p_opt[0] / p_opt[2]) + cx)
    v = float(fy * (p_opt[1] / p_opt[2]) + cy)
    if not (35.0 <= u <= 605.0 and 35.0 <= v <= 445.0):
        return False, 'target_out_of_fov', (round(u, 1), round(v, 1))
    return True, 'ok', (round(u, 1), round(v, 1))


def generate_randomized_shelf_scenarios(
    gen_cfg: RandomShelfGenConfig = RandomShelfGenConfig(),
) -> tuple[list[ShelfScenarioSpec], list[RandomScenarioMeta], dict[str, Any]]:
    """按固定种子与纯几何/观测合法性条件生成可复现随机货架开发集（绝不按策略输赢过滤）。"""
    cfg = get_scene_cfg(gen_cfg.scene_name)
    obj_by_name = {o.name: o for o in cfg.objects}

    # 确定目标池与邻物池（按真实物理尺度过滤超高无法放入货架层的物体，不按策略输赢筛选）
    max_h = float(cfg.shelf_clearance_m) - float(gen_cfg.ceiling_margin_m)
    fit_objs = [o.name for o in cfg.objects if float(o.size[2]) <= max_h]

    if gen_cfg.target_pool is not None:
        target_pool = [n for n in gen_cfg.target_pool if n in obj_by_name and float(obj_by_name[n].size[2]) <= max_h]
    else:
        ycb_grasp_short = {f'ycb_{yid}' for yid in YCB_GRASP_TARGET_IDS} | {'ycb_025_mug'}
        target_pool = [
            n for n in fit_objs
            if (not obj_by_name[n].is_obstacle)
            and (
                (not n.startswith('ycb_'))
                or (n in ycb_grasp_short)
            )
        ]
    neighbor_pool = list(gen_cfg.neighbor_pool) if gen_cfg.neighbor_pool is not None else list(fit_objs)

    # 资产版本签名（绑定 manifest 校验摘要，确保跨机一致）
    manifest = load_ycb_manifest()
    asset_sig = hashlib.sha256(
        json.dumps(
            {k: v.get('archive_sha256', '') for k, v in manifest.get('assets', {}).items()},
            sort_keys=True,
        ).encode('utf-8')
    ).hexdigest()[:12]
    asset_version = f'{gen_cfg.scene_name}:{asset_sig}'

    rng = np.random.default_rng(int(gen_cfg.seed))
    planner = GraspPlanner6D(table_height_m=cfg.shelf_floor_height)
    static_shapes = build_static_fixture_shapes(cfg)
    static_val = UsdCollisionValidator.from_offline_cache(static_shapes)
    q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)

    x_lo = cfg.shelf_front_edge_x + gen_cfg.front_edge_margin_m
    x_hi = cfg.shelf_back_x - gen_cfg.wall_margin_m
    y_half = 0.5 * cfg.shelf_inner_width - gen_cfg.wall_margin_m

    scenarios: list[ShelfScenarioSpec] = []
    metas: list[RandomScenarioMeta] = []
    reject_counts: dict[str, int] = {}

    def _rej(reason: str) -> None:
        reject_counts[reason] = reject_counts.get(reason, 0) + 1

    for attempt in range(1, int(gen_cfg.max_attempts) + 1):
        if len(scenarios) >= int(gen_cfg.num_scenarios):
            break

        # 1) 采样目标实例、位置与朝向
        t_name = str(target_pool[int(rng.integers(0, len(target_pool)))])
        t_spec = obj_by_name[t_name]
        tx = cfg.shelf_front_edge_x + float(rng.uniform(*gen_cfg.target_depth_range_m))
        ty = float(rng.uniform(*gen_cfg.target_y_range_m))
        tyaw = float(rng.uniform(*gen_cfg.target_yaw_range_deg))
        thx, thy = _rotated_xy_half_extents(t_spec, tyaw)
        if not (x_lo + thx <= tx <= x_hi - thx and -(y_half - thy) <= ty <= (y_half - thy)):
            _rej('target_shelf_bounds')
            continue

        # 2) 采样初始底盘站位与首视点，检查纯 CPU IK 与目标 FOV
        bx = float(rng.uniform(*gen_cfg.base_x_range_m))
        by = float(rng.uniform(*gen_cfg.base_y_range_m))
        byaw_deg = float(rng.uniform(*gen_cfg.base_yaw_range_deg))
        base_pose = (round(bx, 3), round(by, 3), round(math.radians(byaw_deg), 4))
        v_first = str(gen_cfg.init_view_pool[int(rng.integers(0, len(gen_cfg.init_view_pool)))])
        t_ctr = np.array([tx, ty, cfg.shelf_floor_height + t_spec.half_height], dtype=np.float64)

        ok_v, v_rsn, uv_px = _check_init_view_and_fov(
            cfg, base_pose, t_ctr, v_first,
            planner=planner, static_val=static_val, static_shapes=static_shapes, q_home=q_home,
        )
        if not ok_v:
            _rej(v_rsn)
            continue

        # 3) 采样 1..4 个邻物（无重复实例，且当 enforce_unique_target_class=True 时严格排除与目标同语义类别的邻物）
        n_neigh_req = int(rng.integers(gen_cfg.num_neighbors_range[0], gen_cfg.num_neighbors_range[1] + 1))
        t_sem_cls = str(t_spec.resolved_semantic_class).strip().lower()
        avail_n = [
            n for n in neighbor_pool
            if n != t_name
            and (
                (not gen_cfg.enforce_unique_target_class)
                or (str(obj_by_name[n].resolved_semantic_class).strip().lower() != t_sem_cls)
            )
        ]
        if len(avail_n) < n_neigh_req:
            n_neigh_req = len(avail_n)
        chosen_neighs = list(rng.choice(avail_n, size=n_neigh_req, replace=False))

        active_objs: dict[str, tuple[float, float, float]] = {
            t_name: (round(tx, 4), round(ty, 4), round(tyaw, 1)),
        }
        placed_ok = True
        has_front_occ = False
        has_extract_gate = False
        flank_gaps: list[float] = []

        for ni, n_name in enumerate(chosen_neighs):
            n_spec = obj_by_name[n_name]
            # 按角色混合采样：前排遮挡/门洞（35%）、左右侧近距夹指干扰（35%）、全局货架杂物（30%）
            mode = str(rng.choice(['front_occ', 'flank_side', 'free_shelf'], p=[0.35, 0.35, 0.30]))
            placed_this = False
            for _sub in range(30):
                nyaw = float(rng.uniform(-90.0, 90.0))
                nhx, nhy = _rotated_xy_half_extents(n_spec, nyaw)
                if mode == 'front_occ':
                    nx = float(rng.uniform(x_lo + nhx, max(x_lo + nhx + 0.01, tx - thx - nhx - 0.015)))
                    ny = float(ty + rng.uniform(-0.14, 0.14))
                elif mode == 'flank_side':
                    side = -1.0 if rng.random() < 0.5 else +1.0
                    gap_sample = float(rng.uniform(0.032, 0.130))
                    nx = float(tx + rng.uniform(-0.07, 0.05))
                    ny = float(ty + side * (thy + nhy + gap_sample))
                else:
                    nx = float(rng.uniform(x_lo + nhx, x_hi - nhx))
                    ny = float(rng.uniform(-(y_half - nhy), (y_half - nhy)))

                if not (x_lo + nhx <= nx <= x_hi - nhx and -(y_half - nhy) <= ny <= (y_half - nhy)):
                    continue
                min_clr = min(
                    _pair_xy_clearance_m(n_spec, nx, ny, nyaw, obj_by_name[k], px, py, pyaw)
                    for k, (px, py, pyaw) in active_objs.items()
                )
                if min_clr < gen_cfg.min_object_gap_m:
                    continue
                active_objs[n_name] = (round(nx, 4), round(ny, 4), round(nyaw, 1))
                if nx < tx - 0.03 and abs(ny - ty) <= 0.13:
                    has_front_occ = True
                if nx < tx - 0.04 and 0.05 <= abs(ny - ty) <= 0.16:
                    has_extract_gate = True
                if abs(nx - tx) <= 0.08:
                    g_t = _pair_xy_clearance_m(n_spec, nx, ny, nyaw, t_spec, tx, ty, tyaw)
                    flank_gaps.append(g_t * 1000.0)
                placed_this = True
                break
            if not placed_this:
                placed_ok = False
                break

        if not placed_ok:
            _rej('neighbor_placement_crowded')
            continue

        # 计算全场景最小物体间距
        names_list = list(active_objs.keys())
        pair_gaps = []
        for i in range(len(names_list)):
            for j in range(i + 1, len(names_list)):
                n1, n2 = names_list[i], names_list[j]
                p1, p2 = active_objs[n1], active_objs[n2]
                pair_gaps.append(_pair_xy_clearance_m(obj_by_name[n1], *p1, obj_by_name[n2], *p2) * 1000.0)
        min_gap_mm = min(pair_gaps) if pair_gaps else 999.0

        idx = len(scenarios) + 1
        sc_id = f'RAND_{gen_cfg.seed}_{idx:03d}_{t_name}'
        density_tag = 'sparse' if n_neigh_req <= 1 else ('mid' if n_neigh_req == 2 else 'dense')
        occ_tag = 'occ' if has_front_occ else ('gate' if has_extract_gate else 'open')
        layout_family = f'rand_{density_tag}_{occ_tag}'
        view_seq = tuple([v_first] + [v for v in ('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique') if v != v_first])

        sc_spec = ShelfScenarioSpec(
            scenario_id=sc_id,
            category=layout_family,
            scene_name=gen_cfg.scene_name,
            target_object=t_name,
            target_class=t_spec.resolved_semantic_class,
            active_objects=active_objs,
            base_pose=base_pose,
            view_sequence=view_seq,
            description=f'Randomized shelf dev #{idx} ({t_name}, {n_neigh_req} neighbors, seed={gen_cfg.seed})',
        )
        is_uniq, same_cls_n = check_scenario_target_class_uniqueness(sc_spec, obj_by_name)
        if gen_cfg.enforce_unique_target_class and not is_uniq:
            _rej('same_class_neighbor_violation')
            continue

        scenarios.append(sc_spec)
        metas.append(
            RandomScenarioMeta(
                index=idx,
                scenario_id=sc_id,
                scene_name=gen_cfg.scene_name,
                asset_version=asset_version,
                seed=int(gen_cfg.seed),
                attempt_idx=attempt,
                target_object=t_name,
                target_class=t_spec.resolved_semantic_class,
                num_neighbors=n_neigh_req,
                layout_family=layout_family,
                instance_split_key=f'inst::{t_name}',
                seed_group=f'seed::{gen_cfg.seed}',
                target_depth_m=round(tx - cfg.shelf_front_edge_x, 4),
                target_y_m=round(ty, 4),
                target_yaw_deg=round(tyaw, 1),
                min_neighbor_gap_mm=round(min_gap_mm, 2),
                min_finger_flank_gap_mm=round(min(flank_gaps), 2) if flank_gaps else None,
                has_front_occluder=has_front_occ,
                has_extract_gate_neighbor=has_extract_gate,
                init_view_name=v_first,
                projected_uv_px=uv_px,
                dataset_split=str(gen_cfg.dataset_split),
                same_class_neighbors=tuple(same_cls_n),
                target_class_multiplicity='single_instance' if is_uniq else 'multi_instance',
            )
        )

    stats = dict(
        config=asdict(gen_cfg),
        asset_version=asset_version,
        requested=int(gen_cfg.num_scenarios),
        generated=len(scenarios),
        total_attempts=attempt if scenarios else int(gen_cfg.max_attempts),
        reject_counts=reject_counts,
        target_pool=target_pool,
        neighbor_pool=neighbor_pool,
    )
    return scenarios, metas, stats


def save_randomized_scenarios_json(
    path: Path,
    scenarios: list[ShelfScenarioSpec],
    metas: list[RandomScenarioMeta],
    stats: dict[str, Any],
) -> None:
    payload = dict(
        schema_version='random_shelf_dev_v1',
        stats=stats,
        scenarios=[
            dict(
                spec=dict(
                    scenario_id=s.scenario_id,
                    category=s.category,
                    scene_name=s.scene_name,
                    target_object=s.target_object,
                    target_class=s.target_class,
                    active_objects={k: list(v) for k, v in s.active_objects.items()},
                    base_pose=list(s.base_pose),
                    view_sequence=list(s.view_sequence),
                    description=s.description,
                ),
                meta=asdict(m),
            )
            for s, m in zip(scenarios, metas)
        ],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def load_randomized_scenarios_json(path: Path) -> tuple[list[ShelfScenarioSpec], list[RandomScenarioMeta], dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    scenarios = []
    metas = []
    obj_maps: dict[str, dict[str, Any]] = {}
    for item in data['scenarios']:
        sp = item['spec']
        sc_obj = ShelfScenarioSpec(
            scenario_id=sp['scenario_id'],
            category=sp['category'],
            scene_name=sp['scene_name'],
            target_object=sp['target_object'],
            target_class=sp['target_class'],
            active_objects={k: tuple(float(x) for x in v) for k, v in sp['active_objects'].items()},
            base_pose=tuple(float(x) for x in sp['base_pose']),
            view_sequence=tuple(sp['view_sequence']),
            description=str(sp.get('description', '')),
        )
        scenarios.append(sc_obj)
        mt = dict(item['meta'])
        mt['projected_uv_px'] = tuple(mt['projected_uv_px'])
        if 'same_class_neighbors' not in mt or 'target_class_multiplicity' not in mt:
            if sc_obj.scene_name not in obj_maps:
                cfg_s = get_scene_cfg(sc_obj.scene_name)
                obj_maps[sc_obj.scene_name] = {o.name: o for o in cfg_s.objects}
            is_u, same_n = check_scenario_target_class_uniqueness(sc_obj, obj_maps[sc_obj.scene_name])
            mt['same_class_neighbors'] = tuple(same_n)
            mt['target_class_multiplicity'] = 'single_instance' if is_u else 'multi_instance'
        else:
            mt['same_class_neighbors'] = tuple(mt['same_class_neighbors'])
        metas.append(RandomScenarioMeta(**mt))
    return scenarios, metas, data.get('stats', {})
