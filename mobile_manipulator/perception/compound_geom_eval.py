"""v2 离线精细复合几何与扫描网格抓取评测器（纯 CPU，独立于 m2b_offline_eval.py，严禁在线导入）。

设计原则与研究边界：
1. 严格保留旧版 `m2b_offline_eval.py` 与历史 `offline_gt_ok` 字段语义，绝不静默覆盖旧结果；
   本模块所有输出均使用独立版本化字段前缀 `geom_eval_v2_*`。
2. 明确区分三类概念：
   - 离散路点精细几何估计（`discrete_waypoint_compound_geom`）：本模块给出的解析/网格近距估计，
     非连续碰撞检测（CCD）；
   - 旧版单几何体/OBB 代理（`legacy_offline_gt_ok`）；
   - 真实连续 PhysX 物理执行结果（仅针对已执行候选，未执行候选物理标签恒为 None）。
3. 明确警示：几何可行 ≠ 物理抓取成功；几何拒止 ≠ 物理必然失败；本模块信息严禁回流在线策略。
4. 支持三类精确物体几何：
   - 多段复合 USD 基本体（直接解析如 `shouldered_bottle.usda` 中的全部 Cylinder/Cube 碰撞段）；
   - YCB 真实扫描网格缓存（读取 `<ycb_id>_geom.npz` 的 4,096 表面采样点与凸包）；
   - 精确解析圆柱（真实圆形截面，消除方形 OBB 外扩保守误差）与精确长方体。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from mobile_manipulator.perception.observed_grasp_candidates import (
    FINGER_PAD_BACK_Z_M,
    FINGER_PAD_HALF_WIDTH_X_M,
    LINK6_COLLIDER_CENTER,
    LINK6_COLLIDER_HALF,
)
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.tasks.grasp_executor_6dof import (
    FINGERTIP_Z_FROM_EEF_M,
    GraspPose6D,
    PARALLEL_FINGER_CENTER_Z_M,
    _fast_box_separation,
)

# 精确匹配 parallel_gripper_usd_colliders.json 的平行夹指半尺寸（m）
FINGER_BOX_HALF_XYZ_M = np.array([0.01600000, 0.01596467, 0.03346467], dtype=np.float64)
FINGER_THICKNESS_Y_M = 2.0 * float(FINGER_BOX_HALF_XYZ_M[1])  # ~31.93 mm

GEOM_EVAL_V2_VERSION = 'v2_compound_mesh_discrete_wp'


@dataclass(frozen=True)
class CylinderSegment:
    """物体局部坐标系下的单个 Z 轴圆柱碰撞段。"""
    name: str
    radius_m: float
    height_m: float
    center_local: tuple[float, float, float]


@dataclass(frozen=True)
class BoxSegment:
    """物体局部坐标系下的单个轴对齐长方体碰撞段。"""
    name: str
    half_extents_m: tuple[float, float, float]
    center_local: tuple[float, float, float]


@dataclass
class ExactObjectGeometry:
    """单个刚体的精确离线几何模型（仅离线评测使用）。"""
    name: str
    geom_kind: str  # 'compound_usda_primitives' | 'scanned_mesh' | 'exact_cylinder' | 'exact_cuboid'
    aabb_min: np.ndarray
    aabb_max: np.ndarray
    surface_points: np.ndarray  # (N, 3) 物体局部坐标系下高密度确定性表面点
    cylinders: tuple[CylinderSegment, ...] = ()
    boxes: tuple[BoxSegment, ...] = ()
    source_path: str | None = None

    @property
    def half_height(self) -> float:
        return 0.5 * float(self.aabb_max[2] - self.aabb_min[2])


def _sample_cylinder_surface(seg: CylinderSegment, *, n_theta: int = 48, dz_m: float = 0.004) -> np.ndarray:
    cx, cy, cz = seg.center_local
    r = float(seg.radius_m)
    h = float(seg.height_m)
    nz = max(4, int(math.ceil(h / max(dz_m, 1e-3))) + 1)
    zs = np.linspace(cz - 0.5 * h, cz + 0.5 * h, nz)
    th = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    pts = []
    # 侧面
    for z in zs:
        ring = np.column_stack([cx + r * ct, cy + r * st, np.full(n_theta, z)])
        pts.append(ring)
    # 顶底圆盘（含中心与同心圆环）
    for z_cap in (cz - 0.5 * h, cz + 0.5 * h):
        pts.append(np.array([[cx, cy, z_cap]], dtype=np.float64))
        for rf in (0.35, 0.70):
            pts.append(np.column_stack([cx + r * rf * ct, cy + r * rf * st, np.full(n_theta, z_cap)]))
    return np.vstack(pts).astype(np.float64)


def _sample_box_surface(seg: BoxSegment, *, step_m: float = 0.006) -> np.ndarray:
    cx, cy, cz = seg.center_local
    hx, hy, hz = seg.half_extents_m
    nx = max(3, int(math.ceil(2.0 * hx / step_m)) + 1)
    ny = max(3, int(math.ceil(2.0 * hy / step_m)) + 1)
    nz = max(3, int(math.ceil(2.0 * hz / step_m)) + 1)
    xs = np.linspace(cx - hx, cx + hx, nx)
    ys = np.linspace(cy - hy, cy + hy, ny)
    zs = np.linspace(cz - hz, cz + hz, nz)
    pts = []
    for sx in (cx - hx, cx + hx):
        yy, zz = np.meshgrid(ys, zs, indexing='ij')
        pts.append(np.column_stack([np.full(yy.size, sx), yy.ravel(), zz.ravel()]))
    for sy in (cy - hy, cy + hy):
        xx, zz = np.meshgrid(xs, zs, indexing='ij')
        pts.append(np.column_stack([xx.ravel(), np.full(xx.size, sy), zz.ravel()]))
    for sz in (cz - hz, cz + hz):
        xx, yy = np.meshgrid(xs, ys, indexing='ij')
        pts.append(np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, sz)]))
    return np.vstack(pts).astype(np.float64)


def _parse_compound_usda_primitives(usda_path: Path) -> tuple[list[CylinderSegment], list[BoxSegment]]:
    """解析 ASCII .usda 中带 PhysicsCollisionAPI 的 Cylinder / Cube 基本体段（零 pxr 依赖）。"""
    text = usda_path.read_text(encoding='utf-8')
    cyls: list[CylinderSegment] = []
    boxes: list[BoxSegment] = []

    block_re = re.compile(
        r'def\s+(Cylinder|Cube)\s+"([^"]+)"\s*\(([^)]*)\)\s*\{([^}]*)\}',
        re.DOTALL,
    )
    for m in block_re.finditer(text):
        kind, name, meta, body = m.group(1), m.group(2), m.group(3), m.group(4)
        if 'PhysicsCollisionAPI' not in meta:
            continue
        t_m = re.search(r'xformOp:translate\s*=\s*\(([^)]+)\)', body)
        ctr = tuple(float(v.strip()) for v in t_m.group(1).split(',')) if t_m else (0.0, 0.0, 0.0)
        if kind == 'Cylinder':
            r_m = re.search(r'double\s+radius\s*=\s*([0-9eE.+\-]+)', body)
            h_m = re.search(r'double\s+height\s*=\s*([0-9eE.+\-]+)', body)
            if r_m and h_m:
                cyls.append(CylinderSegment(name=name, radius_m=float(r_m.group(1)), height_m=float(h_m.group(1)), center_local=ctr))
        elif kind == 'Cube':
            s_m = re.search(r'double\s+size\s*=\s*([0-9eE.+\-]+)', body)
            sc_m = re.search(r'xformOp:scale\s*=\s*\(([^)]+)\)', body)
            base_s = float(s_m.group(1)) if s_m else 2.0
            scale = tuple(float(v.strip()) for v in sc_m.group(1).split(',')) if sc_m else (1.0, 1.0, 1.0)
            half = tuple(0.5 * base_s * scale[i] for i in range(3))
            boxes.append(BoxSegment(name=name, half_extents_m=half, center_local=ctr))
    return cyls, boxes


_GEOM_CACHE: dict[str, ExactObjectGeometry] = {}


def load_exact_object_geometry(spec) -> ExactObjectGeometry:
    """根据 ShelfObjectSpec 加载精确离线几何（自动缓存，支持扫描网格、多段 USD 与精确原语）。"""
    geom_cache_path = getattr(spec, 'geom_cache_path', None)
    usd_path = getattr(spec, 'usd_path', None)
    cache_key = f'{spec.name}|{spec.shape}|{spec.size}|{usd_path}|{geom_cache_path}'
    if cache_key in _GEOM_CACHE:
        return _GEOM_CACHE[cache_key]

    # 1) YCB 真实扫描网格缓存 (.npz)
    if geom_cache_path and Path(geom_cache_path).exists():
        data = np.load(str(geom_cache_path))
        spts = np.asarray(data['surface_points'], dtype=np.float64)
        aabb_min = np.asarray(data['aabb_min'], dtype=np.float64)
        aabb_max = np.asarray(data['aabb_max'], dtype=np.float64)
        geom = ExactObjectGeometry(
            name=spec.name,
            geom_kind='scanned_mesh',
            aabb_min=aabb_min,
            aabb_max=aabb_max,
            surface_points=spts,
            source_path=str(geom_cache_path),
        )
        _GEOM_CACHE[cache_key] = geom
        return geom

    # 2) 多段复合 .usda 基本体（如 shouldered_bottle.usda）
    if usd_path and Path(usd_path).exists() and str(usd_path).endswith('.usda'):
        cyls, boxes = _parse_compound_usda_primitives(Path(usd_path))
        if cyls or boxes:
            pt_chunks = [_sample_cylinder_surface(c) for c in cyls] + [_sample_box_surface(b) for b in boxes]
            spts = np.vstack(pt_chunks)
            geom = ExactObjectGeometry(
                name=spec.name,
                geom_kind='compound_usda_primitives',
                aabb_min=spts.min(axis=0),
                aabb_max=spts.max(axis=0),
                surface_points=spts,
                cylinders=tuple(cyls),
                boxes=tuple(boxes),
                source_path=str(usd_path),
            )
            _GEOM_CACHE[cache_key] = geom
            return geom

    # 3) 精确单一解析圆柱或长方体
    sx, sy, sz = (float(spec.size[0]), float(spec.size[1]), float(spec.size[2]))
    if spec.shape == 'cylinder':
        seg = CylinderSegment(name=spec.name, radius_m=0.5 * sx, height_m=sz, center_local=(0.0, 0.0, 0.0))
        spts = _sample_cylinder_surface(seg)
        geom = ExactObjectGeometry(
            name=spec.name,
            geom_kind='exact_cylinder',
            aabb_min=np.array([-0.5 * sx, -0.5 * sx, -0.5 * sz], dtype=np.float64),
            aabb_max=np.array([+0.5 * sx, +0.5 * sx, +0.5 * sz], dtype=np.float64),
            surface_points=spts,
            cylinders=(seg,),
        )
    else:
        seg = BoxSegment(name=spec.name, half_extents_m=(0.5 * sx, 0.5 * sy, 0.5 * sz), center_local=(0.0, 0.0, 0.0))
        spts = _sample_box_surface(seg)
        geom = ExactObjectGeometry(
            name=spec.name,
            geom_kind='exact_cuboid',
            aabb_min=np.array([-0.5 * sx, -0.5 * sy, -0.5 * sz], dtype=np.float64),
            aabb_max=np.array([+0.5 * sx, +0.5 * sy, +0.5 * sz], dtype=np.float64),
            surface_points=spts,
            boxes=(seg,),
        )
    _GEOM_CACHE[cache_key] = geom
    return geom


# ---------------------------------------------------------------------------
# 精确有向距离与局部截面分析（纯 NumPy / SciPy）
# ---------------------------------------------------------------------------

def _points_to_box_signed_distance(
    pts_w: np.ndarray,
    box_center: np.ndarray,
    box_R: np.ndarray,
    box_half: np.ndarray,
) -> float:
    """点集到定向长方体 (OBB) 的最小有向距离（正=外部净空，负=侵入深度，m）。"""
    if len(pts_w) == 0:
        return 1.0
    local = (pts_w - box_center[None, :]) @ box_R
    q = np.abs(local) - box_half[None, :]
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0.0)
    return float(np.min(outside + inside))


def signed_distance_box_to_geom(
    box: tuple[np.ndarray, np.ndarray, np.ndarray],
    geom: ExactObjectGeometry,
    T_world_obj: np.ndarray,
) -> float:
    """定向盒体（夹指/掌部/连杆/货架板）到精确物体几何的最小有向分离距离（m）。"""
    bc, bR, bh = box
    R_o = T_world_obj[:3, :3]
    p_o = T_world_obj[:3, 3]

    # 对纯长方体用精确 15 轴 SAT
    if geom.geom_kind == 'exact_cuboid' and len(geom.boxes) == 1:
        bseg = geom.boxes[0]
        obj_box = (p_o + R_o @ np.asarray(bseg.center_local), R_o, np.asarray(bseg.half_extents_m))
        return float(_fast_box_separation(box, obj_box))

    # 其余（精确圆柱、多段 USD、真实扫描网格）：高密度表面点到 OBB 精确距离 + 盒角点到圆柱解析内距兜底
    pts_w = geom.surface_points @ R_o.T + p_o[None, :]
    d_pts = _points_to_box_signed_distance(pts_w, bc, bR, bh)

    # 若物体为解析圆柱或多段圆柱，补充检查 OBB 8 角点+6 面中心是否落入圆柱内部（避免稀疏角点穿透）
    if geom.cylinders:
        signs = np.array(
            [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]
            + [[0.0, 0.0, 0.0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            dtype=np.float64,
        )
        box_pts_w = bc[None, :] + (signs * bh[None, :]) @ bR.T
        box_pts_o = (box_pts_w - p_o[None, :]) @ R_o
        for seg in geom.cylinders:
            c = np.asarray(seg.center_local, dtype=np.float64)
            rel = box_pts_o - c[None, :]
            dr = np.hypot(rel[:, 0], rel[:, 1]) - seg.radius_m
            dz = np.abs(rel[:, 2]) - 0.5 * seg.height_m
            out_d = np.hypot(np.maximum(dr, 0.0), np.maximum(dz, 0.0))
            in_d = np.minimum(np.maximum(dr, dz), 0.0)
            d_pts = min(d_pts, float(np.min(out_d + in_d)))
    return float(d_pts)


def _cylinder_to_cylinder_distance_world(
    seg1: CylinderSegment, T1: np.ndarray,
    seg2: CylinderSegment, T2: np.ndarray,
) -> float | None:
    """当两个圆柱段均近竖直（|z1·z2| > 0.999）时给出精确解析圆柱-圆柱分离距离（m）。"""
    z1 = T1[:3, 2]
    z2 = T2[:3, 2]
    if abs(float(np.dot(z1, z2))) < 0.999 or abs(float(z1[2])) < 0.999:
        return None
    c1 = T1[:3, 3] + T1[:3, :3] @ np.asarray(seg1.center_local, dtype=np.float64)
    c2 = T2[:3, 3] + T2[:3, :3] @ np.asarray(seg2.center_local, dtype=np.float64)
    d_xy = math.hypot(float(c1[0] - c2[0]), float(c1[1] - c2[1])) - (seg1.radius_m + seg2.radius_m)
    d_z = abs(float(c1[2] - c2[2])) - 0.5 * (seg1.height_m + seg2.height_m)
    if d_xy > 0.0 and d_z > 0.0:
        return math.hypot(d_xy, d_z)
    return max(d_xy, d_z)


def clearance_between_geoms(
    geom1: ExactObjectGeometry, T1: np.ndarray,
    geom2: ExactObjectGeometry, T2: np.ndarray,
) -> float:
    """计算两个精确刚体在给定世界姿态下的最小分离距离（正=净空，负=估计穿透，m）。"""
    # 1) 双方均为竖直圆柱/多段圆柱（如 shouldered_bottle vs can）-> 精确解析下界！
    if geom1.cylinders and geom2.cylinders and not geom1.boxes and not geom2.boxes:
        best = float('inf')
        all_vertical = True
        for s1 in geom1.cylinders:
            for s2 in geom2.cylinders:
                d = _cylinder_to_cylinder_distance_world(s1, T1, s2, T2)
                if d is None:
                    all_vertical = False
                    break
                best = min(best, d)
            if not all_vertical:
                break
        if all_vertical and math.isfinite(best):
            return float(best)

    # 2) 一方为精确长方体 -> 用 box_to_geom 有向距离
    if geom2.geom_kind == 'exact_cuboid' and len(geom2.boxes) == 1:
        b2 = geom2.boxes[0]
        box2 = (T2[:3, 3] + T2[:3, :3] @ np.asarray(b2.center_local), T2[:3, :3], np.asarray(b2.half_extents_m))
        return signed_distance_box_to_geom(box2, geom1, T1)
    if geom1.geom_kind == 'exact_cuboid' and len(geom1.boxes) == 1:
        b1 = geom1.boxes[0]
        box1 = (T1[:3, 3] + T1[:3, :3] @ np.asarray(b1.center_local), T1[:3, :3], np.asarray(b1.half_extents_m))
        return signed_distance_box_to_geom(box1, geom2, T2)

    # 3) 通用精确表面点集近距（cKDTree），并对圆柱/扫描网格检查是否相互落入对方内部
    p1 = geom1.surface_points @ T1[:3, :3].T + T1[:3, 3][None, :]
    p2 = geom2.surface_points @ T2[:3, :3].T + T2[:3, 3][None, :]
    # 快速 AABB 粗筛
    a1_lo, a1_hi = p1.min(axis=0), p1.max(axis=0)
    a2_lo, a2_hi = p2.min(axis=0), p2.max(axis=0)
    aabb_gap = np.maximum(np.maximum(a1_lo - a2_hi, a2_lo - a1_hi), 0.0)
    if float(np.linalg.norm(aabb_gap)) > 0.15:
        return float(np.linalg.norm(aabb_gap))

    tree2 = cKDTree(p2)
    dists, _ = tree2.query(p1, k=1)
    min_d = float(np.min(dists))

    # 检查穿透符号：若另一方为解析圆柱，直接判点是否落入圆柱内
    if geom2.cylinders:
        p1_in_2 = (p1 - T2[:3, 3][None, :]) @ T2[:3, :3]
        for seg in geom2.cylinders:
            rel = p1_in_2 - np.asarray(seg.center_local)[None, :]
            dr = np.hypot(rel[:, 0], rel[:, 1]) - seg.radius_m
            dz = np.abs(rel[:, 2]) - 0.5 * seg.height_m
            inside = np.maximum(dr, dz)
            min_in = float(np.min(inside))
            if min_in < 0.0:
                return min_in
    return min_d


def analyze_compound_local_grasp_slice(
    geom: ExactObjectGeometry,
    T_world_obj: np.ndarray,
    eef_w: np.ndarray,
    R_w: np.ndarray,
    *,
    pregrasp_backoff_m: float = 0.08,
    finger_half_x_m: float = FINGER_PAD_HALF_WIDTH_X_M,
    finger_back_z_m: float = FINGER_PAD_BACK_Z_M,
    fingertip_z_m: float = FINGERTIP_Z_FROM_EEF_M,
) -> dict[str, Any]:
    """在真实复合碰撞几何/扫描网格上分析给定抓取高度与姿态下的局部有效夹持截面。

    与旧单圆柱代理的关键区别：
    - 仅统计实际落入有限夹指长度与宽度的进近扫掠切片（|x_eef| <= 16mm, z_eef ∈ [back_z - backoff, tip_z]）；
    - 对带瓶肩水瓶、黄芥末瓶、清洁剂瓶与马克杯自动给出真实抓取高度处的截面跨宽与对称有效宽。
    """
    pts_w = geom.surface_points @ T_world_obj[:3, :3].T + T_world_obj[:3, 3][None, :]
    pts_eef = (pts_w - eef_w[None, :]) @ R_w

    # 1) 闭合位置夹指面接触切片（z ∈ [back_z, tip_z], |x| <= finger_half_x）
    in_pad = (
        (np.abs(pts_eef[:, 0]) <= finger_half_x_m + 0.001)
        & (pts_eef[:, 2] >= finger_back_z_m - 0.001)
        & (pts_eef[:, 2] <= fingertip_z_m + 0.001)
    )
    # 2) 进近扫掠通道（夹指张开从 pregrasp 推进至 grasp 经过的所有物体点：z ∈ [back_z, tip_z + backoff]）
    #    注意：pregrasp 时夹爪沿 -approach (-Z_eef) 后退 backoff，物体相对夹爪在 +Z_eef 前方 ->
    #    实际上 pregrasp_eef = eef - backoff * approach，所以物体在 pregrasp 系的 z_pre = z_grasp + backoff！
    #    推进过程中任意 t∈[0,1]，物体在夹爪系的 z(t) = z_grasp + t*backoff，落在夹指面 [back_z, tip_z]
    #    等价于 z_grasp ∈ [back_z - backoff, tip_z]！
    in_sweep = (
        (np.abs(pts_eef[:, 0]) <= finger_half_x_m + 0.001)
        & (pts_eef[:, 2] >= finger_back_z_m - pregrasp_backoff_m - 0.001)
        & (pts_eef[:, 2] <= fingertip_z_m + 0.001)
    )

    has_contact = bool(np.sum(in_pad) >= 4)
    if not has_contact and not np.any(in_sweep):
        return dict(
            has_contact=False,
            contact_points=0,
            local_span_width_m=0.0,
            local_sym_width_m=0.0,
            sweep_sym_width_m=0.0,
            center_offset_y_m=0.0,
            contact_world_z_min_m=None,
            contact_world_z_max_m=None,
        )

    pad_pts = pts_eef[in_pad] if has_contact else pts_eef[in_sweep]
    sweep_pts = pts_eef[in_sweep] if np.any(in_sweep) else pad_pts
    pad_w = pts_w[in_pad] if has_contact else pts_w[in_sweep]

    y_min = float(pad_pts[:, 1].min())
    y_max = float(pad_pts[:, 1].max())
    span_w = max(0.0, y_max - y_min)
    sym_w = 2.0 * max(abs(y_min), abs(y_max))
    sweep_sym_w = 2.0 * float(np.max(np.abs(sweep_pts[:, 1])))
    return dict(
        has_contact=has_contact,
        contact_points=int(np.sum(in_pad)),
        local_span_width_m=span_w,
        local_sym_width_m=sym_w,
        sweep_sym_width_m=sweep_sym_w,
        center_offset_y_m=0.5 * (y_min + y_max),
        contact_world_z_min_m=float(pad_w[:, 2].min()),
        contact_world_z_max_m=float(pad_w[:, 2].max()),
    )


def _open_finger_boxes(eef_w: np.ndarray, R_w: np.ndarray, opening_m: float) -> tuple[tuple, tuple]:
    """返回平行夹爪在给定净开口 opening_m 下的左/右夹指精确世界 OBB。"""
    half_y = float(FINGER_BOX_HALF_XYZ_M[1])
    y_off = 0.5 * float(opening_m) + half_y
    z_c = float(PARALLEL_FINGER_CENTER_Z_M)
    c_l = eef_w + R_w @ np.array([0.0, +y_off, z_c], dtype=np.float64)
    c_r = eef_w + R_w @ np.array([0.0, -y_off, z_c], dtype=np.float64)
    return (c_l, R_w, FINGER_BOX_HALF_XYZ_M), (c_r, R_w, FINGER_BOX_HALF_XYZ_M)


def _build_discrete_extract_waypoints(
    grasp: GraspPose6D,
    *,
    target_pos_w: np.ndarray,
) -> list[np.ndarray]:
    """构造与 grasp_executor_6dof.py 对应的离散微抬→水平抽出→外抬平移增量列表（世界系 Δp）。"""
    deltas: list[np.ndarray] = [np.zeros(3, dtype=np.float64)]
    if grasp.retract_mode == 'vertical':
        n_lift = 6
        for k in range(1, n_lift + 1):
            deltas.append(np.array([0.0, 0.0, grasp.lift_height_m * (k / n_lift)], dtype=np.float64))
        return deltas

    # shelf_extract：微抬 -> 沿接近方向水平投影反向抽出至 extract_clear_x_m -> 外抬
    ml = float(grasp.micro_lift_m)
    for k in (1, 2):
        deltas.append(np.array([0.0, 0.0, ml * (k / 2.0)], dtype=np.float64))

    app = np.asarray(grasp.approach_dir_w, dtype=np.float64)
    back_xy = np.array([-app[0], -app[1]], dtype=np.float64)
    bn = float(np.linalg.norm(back_xy))
    if bn < 1e-6:
        back_xy = np.array([-1.0, 0.0], dtype=np.float64)
    else:
        back_xy = back_xy / bn
    if back_xy[0] > -0.25:
        back_xy = np.array([-1.0, 0.0], dtype=np.float64)

    gc = np.asarray(grasp.grasp_center_w, dtype=np.float64)
    dx_need = max(0.0, float(gc[0]) - float(grasp.extract_clear_x_m))
    dist_total = dx_need / max(abs(float(back_xy[0])), 0.25)
    n_ext = max(2, int(math.ceil(dist_total / max(float(grasp.extract_step_m), 0.015))))
    for k in range(1, n_ext + 1):
        s = dist_total * (k / float(n_ext))
        deltas.append(np.array([back_xy[0] * s, back_xy[1] * s, ml], dtype=np.float64))

    # 外抬阶段
    end_ext = deltas[-1].copy()
    extra_lift = max(0.0, float(grasp.post_extract_lift_m) - ml)
    for k in (1, 2):
        d = end_ext.copy()
        d[2] += extra_lift * (k / 2.0)
        deltas.append(d)
    return deltas


@dataclass
class CompoundGeomEvalResult:
    """v2 精细复合/网格几何复核结构化报告（严禁直接等同于真实 PhysX 物理成败标签）。"""
    geom_eval_version: str = GEOM_EVAL_V2_VERSION
    estimation_type: str = 'discrete_waypoint_compound_geom'
    is_continuous_ccd: bool = False
    equals_physical_outcome: bool = False
    target_name: str = ''
    target_geom_kind: str = ''
    flipped_180: bool = False
    preopen_m: float = 0.0
    # 1) 局部夹持截面与预开口
    has_finger_contact: bool = False
    local_span_width_mm: float = 0.0
    local_sym_width_mm: float = 0.0
    sweep_sym_width_mm: float = 0.0
    local_center_offset_y_mm: float = 0.0
    contact_z_min_mm: float | None = None
    contact_z_max_mm: float | None = None
    preopen_margin_mm: float = 0.0
    # 2) 有限夹指/掌部/腕部相机相对目标与邻物的精细净空
    finger_vs_target_approach_clearance_mm: float = 0.0
    finger_vs_neighbor_approach_clearance_mm: float = 1000.0
    finger_vs_shelf_approach_clearance_mm: float = 1000.0
    palm_vs_target_clearance_mm: float = 0.0
    palm_vs_neighbor_clearance_mm: float = 1000.0
    palm_vs_shelf_clearance_mm: float = 1000.0
    # 3) 持物微抬与抽出扫掠体积（离散路点估计）
    held_extract_neighbor_clearance_mm: float = 1000.0
    held_extract_worst_neighbor: str = ''
    held_extract_worst_wp_idx: int = -1
    held_extract_shelf_clearance_mm: float = 1000.0
    # 4) 综合几何判定与全部违例/偏紧清单
    geom_eval_v2_ok: bool = False
    geom_eval_v2_reasons: list[str] = field(default_factory=list)
    # 5) 对照旧代理与真实物理（可选填充）
    legacy_offline_gt_ok: bool | None = None
    actual_physx_success: bool | None = None  # 未执行恒为 None

    def to_flat_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_candidate_compound_geom(
    grasp: GraspPose6D,
    *,
    target_spec,
    target_pos_w: np.ndarray,
    target_quat_wxyz: np.ndarray,
    neighbor_specs_and_poses: list[tuple[Any, np.ndarray, np.ndarray]],
    static_box_specs: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...] = (),
    flipped_180: bool = False,
    legacy_offline_gt_ok: bool | None = None,
    actual_physx_success: bool | None = None,
    preopen_min_margin_mm: float = 4.0,
    palm_target_min_clr_mm: float = -4.0,
) -> CompoundGeomEvalResult:
    """对单个 6-DoF 抓取位姿执行完整的 v2 精细复合/网格几何复核。"""
    t_geom = load_exact_object_geometry(target_spec)
    T_target = pose_matrix(target_pos_w, target_quat_wxyz)
    R_w = grasp.rotation_matrix(flip_180=bool(flipped_180))
    eef_grasp = grasp.eef_position_w()
    app = np.asarray(grasp.approach_dir_w, dtype=np.float64)
    app = app / max(float(np.linalg.norm(app)), 1e-9)
    preopen = float(grasp.resolved_pregrasp_opening_m())

    # 1) 局部夹持截面分析
    sl = analyze_compound_local_grasp_slice(
        t_geom,
        T_target,
        eef_grasp,
        R_w,
        pregrasp_backoff_m=float(grasp.pregrasp_backoff_m),
    )
    preopen_margin_mm = (preopen - float(sl['sweep_sym_width_m'])) * 1000.0

    # 2) 沿 pregrasp -> grasp 离散采样 5 步检查有限夹指厚度与掌部/D435 支架净空
    n_geoms = [
        (nspec.name, load_exact_object_geometry(nspec), pose_matrix(npos, nquat))
        for nspec, npos, nquat in neighbor_specs_and_poses
    ]
    static_boxes = [
        (np.asarray(ctr, dtype=np.float64), np.eye(3, dtype=np.float64), 0.5 * np.asarray(sz, dtype=np.float64))
        for _p, sz, ctr in static_box_specs
    ]

    min_f_target = float('inf')
    min_f_neigh = float('inf')
    min_f_shelf = float('inf')
    min_p_target = float('inf')
    min_p_neigh = float('inf')
    min_p_shelf = float('inf')

    for frac in np.linspace(1.0, 0.0, 5):
        eef_t = eef_grasp - float(frac) * float(grasp.pregrasp_backoff_m) * app
        fl_box, fr_box = _open_finger_boxes(eef_t, R_w, preopen)
        palm_box = (eef_t + R_w @ LINK6_COLLIDER_CENTER, R_w, LINK6_COLLIDER_HALF)

        for fb in (fl_box, fr_box):
            min_f_target = min(min_f_target, signed_distance_box_to_geom(fb, t_geom, T_target))
            for _nm, ng, T_n in n_geoms:
                min_f_neigh = min(min_f_neigh, signed_distance_box_to_geom(fb, ng, T_n))
            for sb in static_boxes:
                min_f_shelf = min(min_f_shelf, float(_fast_box_separation(fb, sb)))

        min_p_target = min(min_p_target, signed_distance_box_to_geom(palm_box, t_geom, T_target))
        for _nm, ng, T_n in n_geoms:
            min_p_neigh = min(min_p_neigh, signed_distance_box_to_geom(palm_box, ng, T_n))
        for sb in static_boxes:
            min_p_shelf = min(min_p_shelf, float(_fast_box_separation(palm_box, sb)))

    # 3) 持物微抬与完整抽出扫掠净空（离散路点估计）
    deltas = _build_discrete_extract_waypoints(grasp, target_pos_w=np.asarray(target_pos_w, dtype=np.float64))
    min_ext_neigh = float('inf')
    worst_neigh = ''
    worst_wp = -1
    min_ext_shelf = float('inf')

    for wp_i, dp in enumerate(deltas):
        T_held = T_target.copy()
        T_held[:3, 3] = T_target[:3, 3] + dp
        for nm, ng, T_n in n_geoms:
            d_n = clearance_between_geoms(t_geom, T_held, ng, T_n)
            if d_n < min_ext_neigh:
                min_ext_neigh = d_n
                worst_neigh = nm
                worst_wp = wp_i
        # 仅微抬后（wp_i >= 1）检查与货架（底板在 wp_i=0 自然接触，从微抬后应完全分离）
        if wp_i >= 1:
            for sb in static_boxes:
                min_ext_shelf = min(min_ext_shelf, signed_distance_box_to_geom(sb, t_geom, T_held))

    f_target_mm = min_f_target * 1000.0 if math.isfinite(min_f_target) else 1000.0
    f_neigh_mm = min_f_neigh * 1000.0 if math.isfinite(min_f_neigh) else 1000.0
    f_shelf_mm = min_f_shelf * 1000.0 if math.isfinite(min_f_shelf) else 1000.0
    p_target_mm = min_p_target * 1000.0 if math.isfinite(min_p_target) else 1000.0
    p_neigh_mm = min_p_neigh * 1000.0 if math.isfinite(min_p_neigh) else 1000.0
    p_shelf_mm = min_p_shelf * 1000.0 if math.isfinite(min_p_shelf) else 1000.0
    ext_neigh_mm = min_ext_neigh * 1000.0 if math.isfinite(min_ext_neigh) else 1000.0
    ext_shelf_mm = min_ext_shelf * 1000.0 if math.isfinite(min_ext_shelf) else 1000.0

    reasons: list[str] = []
    if not sl['has_contact']:
        reasons.append('v2_no_finger_contact_slice')
    if preopen_margin_mm < preopen_min_margin_mm:
        reasons.append(f'v2_preopen_margin_tight({preopen_margin_mm:+.1f}mm<{preopen_min_margin_mm:.1f}mm)')
    if f_target_mm < -1.0:
        reasons.append(f'v2_finger_hits_target_on_approach({f_target_mm:+.1f}mm)')
    if p_target_mm < palm_target_min_clr_mm:
        reasons.append(f'v2_palm_shoves_target({p_target_mm:+.1f}mm)')
    if f_neigh_mm < 0.0:
        reasons.append(f'v2_finger_hits_neighbor({f_neigh_mm:+.1f}mm)')
    if p_neigh_mm < 0.0:
        reasons.append(f'v2_palm_hits_neighbor({p_neigh_mm:+.1f}mm)')
    if f_shelf_mm < 0.0 or p_shelf_mm < 0.0:
        reasons.append(f'v2_gripper_hits_shelf(f={f_shelf_mm:+.1f}mm,p={p_shelf_mm:+.1f}mm)')
    if ext_neigh_mm < 0.0:
        reasons.append(f'v2_held_extract_hits_neighbor({worst_neigh}@wp{worst_wp}:{ext_neigh_mm:+.1f}mm)')
    if ext_shelf_mm < 0.0:
        reasons.append(f'v2_held_extract_hits_shelf({ext_shelf_mm:+.1f}mm)')

    return CompoundGeomEvalResult(
        target_name=target_spec.name,
        target_geom_kind=t_geom.geom_kind,
        flipped_180=bool(flipped_180),
        preopen_m=round(preopen, 5),
        has_finger_contact=bool(sl['has_contact']),
        local_span_width_mm=round(float(sl['local_span_width_m']) * 1000.0, 2),
        local_sym_width_mm=round(float(sl['local_sym_width_m']) * 1000.0, 2),
        sweep_sym_width_mm=round(float(sl['sweep_sym_width_m']) * 1000.0, 2),
        local_center_offset_y_mm=round(float(sl['center_offset_y_m']) * 1000.0, 2),
        contact_z_min_mm=round(sl['contact_world_z_min_m'] * 1000.0, 2) if sl['contact_world_z_min_m'] is not None else None,
        contact_z_max_mm=round(sl['contact_world_z_max_m'] * 1000.0, 2) if sl['contact_world_z_max_m'] is not None else None,
        preopen_margin_mm=round(preopen_margin_mm, 2),
        finger_vs_target_approach_clearance_mm=round(f_target_mm, 2),
        finger_vs_neighbor_approach_clearance_mm=round(f_neigh_mm, 2),
        finger_vs_shelf_approach_clearance_mm=round(f_shelf_mm, 2),
        palm_vs_target_clearance_mm=round(p_target_mm, 2),
        palm_vs_neighbor_clearance_mm=round(p_neigh_mm, 2),
        palm_vs_shelf_clearance_mm=round(p_shelf_mm, 2),
        held_extract_neighbor_clearance_mm=round(ext_neigh_mm, 2),
        held_extract_worst_neighbor=worst_neigh,
        held_extract_worst_wp_idx=int(worst_wp),
        held_extract_shelf_clearance_mm=round(ext_shelf_mm, 2),
        geom_eval_v2_ok=(len(reasons) == 0),
        geom_eval_v2_reasons=reasons,
        legacy_offline_gt_ok=legacy_offline_gt_ok,
        actual_physx_success=actual_physx_success,
    )
