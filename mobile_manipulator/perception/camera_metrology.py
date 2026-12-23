"""相机光学系可量测性核验：手工平面区域、已知长度参照、帧间波动与原图叠加（exp12_real_offline · 任务 B）。

核心原则：
1. 必须从任务 A 的严格验收入口 `load_audited_capture_frames` / `require_audit_accepted` 获取已验收数据；
   验收失败时直接抛 `CaptureAuditError`，严禁在存在异常时继续量测。
2. 明确区分三类不可混用的几何量：
   - 光轴深度 `optical_axis_z_m`（沿相机 `+Z` 坐标，受平面倾角影响）；
   - 点到平面垂距 `point_to_plane`（局部平整度，对全局深度比例缩放不敏感）；
   - 三维欧氏长度 `measured_3d_length_mm`（两点三维弦长，结合已知实测尺寸才能检出尺度偏差）。
3. 缺少实测参照尺寸或实测垂距时，将绝对误差显式标记为 `unmeasured_no_caliper_reference` /
   `unmeasured_no_physical_reference`，禁止猜测真实尺寸。
4. 纯 Python 标准库 + NumPy（零 OpenCV / Matplotlib / PIL / ROS / Isaac 依赖）。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from mobile_manipulator.perception.real_capture_audit import (
    StrictAuditConfig,
    StrictCaptureAuditResult,
    load_audited_capture_frames,
    require_audit_accepted,
)
from mobile_manipulator.perception.rgbd import backproject
from mobile_manipulator.real_io.frame import RGBDFrame
from mobile_manipulator.viz.real_pointcloud_viewer import (
    depth_to_colormap_rgb,
    encode_rgb_png_bytes,
)

GEOMETRY_QUANTITY_DEFINITIONS_ZH: dict[str, str] = {
    'optical_axis_z_m': '沿相机光学系 +Z 轴的深度分量（distance_to_image_plane）。倾斜平面即使完全平整，其光轴深度跨度 span_mm 依然很大。',
    'point_to_plane_distance_mm': '三维点到拟合平面的垂向正交距离，反映局部平整度；若深度存在全局比例缩放 Z\'=sZ，平面仍严格平整（残差仍接近 0 mm）。',
    'segment_3d_length_mm': '相机光学系中两特征点之间的三维欧氏距离 ||p2 - p1||_2；受深度尺度因子 s 与内参 K 共同影响，需对照实测物理尺长才能判定绝对尺度误差。',
}

_ROI_PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 235, 255),    # cyan
    (255, 220, 40),   # yellow
    (255, 70, 210),   # magenta
    (80, 255, 110),   # lime
    (255, 130, 40),   # orange
)


@dataclass(frozen=True)
class MetrologyQualityConfig:
    """相机光学系量测的几何退化与深度分层拦截阈值（独立于已知参照长度，禁止反向修正）。"""
    min_roi_valid_pixels: int = 9
    min_roi_pixel_minor_rms_px: float = 0.75
    min_roi_3d_minor_rms_mm: float = 1.0
    min_roi_inplane_aspect_ratio: float = 0.02
    max_inlier_thickness_to_minor_span_ratio: float = 0.5
    max_roi_outlier_fraction: float = 0.35
    max_patch_depth_span_mm: float = 25.0
    max_patch_sorted_gap_mm: float = 15.0
    max_patch_neighbor_step_mm: float = 15.0
    max_center_vs_median_diff_mm: float = 10.0
    min_endpoint_plane_tol_mm: float = 15.0
    endpoint_plane_p95_multiplier: float = 5.0


@dataclass(frozen=True)
class PlanarRoiSpec:
    """手工指定的平面图像区域（矩形或多边形，像素坐标 u=列/x, v=行/y）。"""
    name: str
    kind: str = 'rect'  # 'rect' | 'polygon'
    rect_uv: tuple[int, int, int, int] | None = None            # (u0, v0, u1_excl, v1_excl)
    polygon_uv: tuple[tuple[float, float], ...] | None = None   # [(u, v), ...]
    known_origin_to_plane_distance_m: float | None = None
    note_zh: str = ''


@dataclass(frozen=True)
class LengthReferenceSpec:
    """可选的已知或待测三维长度参照线段（由原图像素端点定义）。"""
    name: str
    p1_uv: tuple[int, int]
    p2_uv: tuple[int, int]
    roi_name: str | None = None
    patch_radius_px: int = 2
    known_length_m: float | None = None
    note_zh: str = ''


def validate_metrology_specs(
    roi_specs: Sequence[PlanarRoiSpec],
    length_specs: Sequence[LengthReferenceSpec] = (),
    *,
    image_hw: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    """显式校验相机量测请求配置（拒绝空请求、重名覆盖、零长同像素线段、无效 ROI 引用及越界）。"""
    errors: list[dict[str, Any]] = []
    if not roi_specs:
        if length_specs:
            errors.append({
                'field': 'rois',
                'kind': 'missing_required_roi',
                'message': 'length_references requires at least one valid PlanarRoiSpec in rois.',
            })
        else:
            errors.append({
                'field': 'rois',
                'kind': 'empty_metrology_request',
                'message': 'Explicit metrology request requires at least one PlanarRoiSpec in rois.',
            })

    seen_roi_names: set[str] = set()
    for idx, spec in enumerate(roi_specs):
        prefix = f'rois[{idx}]'
        if not isinstance(spec.name, str) or not spec.name.strip():
            errors.append({
                'field': f'{prefix}.name',
                'kind': 'empty_roi_name',
                'message': f'ROI #{idx} name must be a non-empty string, got {spec.name!r}.',
            })
        else:
            rname = spec.name
            if rname in seen_roi_names:
                errors.append({
                    'field': f'{prefix}.name',
                    'kind': 'duplicate_roi_name',
                    'name': rname,
                    'message': f'Duplicate ROI name {rname!r} would overwrite an earlier ROI result.',
                })
            else:
                seen_roi_names.add(rname)

        if spec.known_origin_to_plane_distance_m is not None:
            kd = spec.known_origin_to_plane_distance_m
            if isinstance(kd, bool) or not isinstance(kd, (int, float)) or not math.isfinite(float(kd)) or float(kd) <= 0.0:
                errors.append({
                    'field': f'{prefix}.known_origin_to_plane_distance_m',
                    'kind': 'invalid_known_distance',
                    'message': f'ROI {spec.name!r} known_origin_to_plane_distance_m must be finite > 0, got {kd!r}.',
                })

        if spec.kind not in ('rect', 'polygon'):
            errors.append({
                'field': f'{prefix}.kind',
                'kind': 'unsupported_roi_kind',
                'message': f'ROI {spec.name!r} unsupported kind={spec.kind!r}; expected "rect" or "polygon".',
            })
        elif image_hw is not None:
            h, w = int(image_hw[0]), int(image_hw[1])
            try:
                _ = build_roi_mask(spec, h, w)
            except ValueError as exc:
                errors.append({
                    'field': prefix,
                    'kind': 'invalid_roi_geometry',
                    'name': spec.name,
                    'message': str(exc),
                })

    seen_length_names: set[str] = set()
    for idx, lspec in enumerate(length_specs):
        prefix = f'length_references[{idx}]'
        if not isinstance(lspec.name, str) or not lspec.name.strip():
            errors.append({
                'field': f'{prefix}.name',
                'kind': 'empty_length_name',
                'message': f'Length reference #{idx} name must be a non-empty string, got {lspec.name!r}.',
            })
        else:
            lname = lspec.name
            if lname in seen_length_names:
                errors.append({
                    'field': f'{prefix}.name',
                    'kind': 'duplicate_length_name',
                    'name': lname,
                    'message': f'Duplicate length_reference name {lname!r} would overwrite an earlier result.',
                })
            else:
                seen_length_names.add(lname)

        pts_ok = True
        parsed_pts: list[tuple[int, int]] = []
        for pname, pval in (('p1_uv', lspec.p1_uv), ('p2_uv', lspec.p2_uv)):
            if (not isinstance(pval, (tuple, list)) or len(pval) != 2
                    or any(type(c) is not int or c < 0 for c in pval)):
                pts_ok = False
                errors.append({
                    'field': f'{prefix}.{pname}',
                    'kind': 'invalid_endpoint_pixel',
                    'name': lspec.name,
                    'message': f'Length reference {lspec.name!r} {pname} must be 2 non-negative ints, got {pval!r}.',
                })
            else:
                u, v = int(pval[0]), int(pval[1])
                parsed_pts.append((u, v))
                if image_hw is not None:
                    h, w = int(image_hw[0]), int(image_hw[1])
                    if not (0 <= u < w and 0 <= v < h):
                        pts_ok = False
                        errors.append({
                            'field': f'{prefix}.{pname}',
                            'kind': 'endpoint_out_of_bounds',
                            'name': lspec.name,
                            'message': f'Length reference {lspec.name!r} {pname}={(u, v)} out of image bounds ({w}x{h}).',
                        })

        if pts_ok and len(parsed_pts) == 2 and parsed_pts[0] == parsed_pts[1]:
            errors.append({
                'field': f'{prefix}.p1_uv/p2_uv',
                'kind': 'identical_endpoints',
                'name': lspec.name,
                'message': f'Length reference {lspec.name!r} has identical endpoints p1_uv == p2_uv == {list(parsed_pts[0])}.',
            })

        if type(lspec.patch_radius_px) is not int or lspec.patch_radius_px < 0:
            errors.append({
                'field': f'{prefix}.patch_radius_px',
                'kind': 'invalid_patch_radius',
                'name': lspec.name,
                'message': f'Length reference {lspec.name!r} patch_radius_px must be a non-negative int, got {lspec.patch_radius_px!r}.',
            })

        if lspec.known_length_m is not None:
            kl = lspec.known_length_m
            if isinstance(kl, bool) or not isinstance(kl, (int, float)) or not math.isfinite(float(kl)) or float(kl) <= 0.0:
                errors.append({
                    'field': f'{prefix}.known_length_m',
                    'kind': 'invalid_known_length',
                    'name': lspec.name,
                    'message': f'Length reference {lspec.name!r} known_length_m must be finite > 0, got {kl!r}.',
                })

        if lspec.roi_name is not None:
            if not isinstance(lspec.roi_name, str) or not lspec.roi_name.strip():
                errors.append({
                    'field': f'{prefix}.roi_name',
                    'kind': 'invalid_roi_reference',
                    'name': lspec.name,
                    'message': f'Length reference {lspec.name!r} roi_name must be a non-empty string or None, got {lspec.roi_name!r}.',
                })
            elif lspec.roi_name not in seen_roi_names:
                errors.append({
                    'field': f'{prefix}.roi_name',
                    'kind': 'unknown_roi_reference',
                    'name': lspec.name,
                    'roi_name': lspec.roi_name,
                    'message': f'Length reference {lspec.name!r} references unknown roi_name={lspec.roi_name!r}.',
                })

    return errors


def build_roi_mask(spec: PlanarRoiSpec, height: int, width: int) -> np.ndarray:
    """按像素中心 (u, v) 生成 HxW 布尔区域掩膜并严格校验越界。"""
    h, w = int(height), int(width)
    if spec.kind == 'rect':
        if spec.rect_uv is None or len(spec.rect_uv) != 4:
            raise ValueError(f'ROI {spec.name!r} kind="rect" requires 4-tuple rect_uv=(u0,v0,u1,v1)')
        u0, v0, u1, v1 = [int(x) for x in spec.rect_uv]
        if not (0 <= u0 < u1 <= w and 0 <= v0 < v1 <= h):
            raise ValueError(
                f'ROI {spec.name!r} rect_uv={(u0, v0, u1, v1)} out of image bounds ({w}x{h})'
            )
        mask = np.zeros((h, w), dtype=bool)
        mask[v0:v1, u0:u1] = True
        return mask

    if spec.kind == 'polygon':
        if spec.polygon_uv is None or len(spec.polygon_uv) < 3:
            raise ValueError(f'ROI {spec.name!r} kind="polygon" requires >= 3 vertices')
        verts = np.asarray(spec.polygon_uv, dtype=np.float64)
        if verts.ndim != 2 or verts.shape[1] != 2 or not np.isfinite(verts).all():
            raise ValueError(f'ROI {spec.name!r} has invalid polygon vertices')
        if (verts[:, 0].min() < 0 or verts[:, 0].max() >= w
                or verts[:, 1].min() < 0 or verts[:, 1].max() >= h):
            raise ValueError(f'ROI {spec.name!r} polygon vertices out of image bounds ({w}x{h})')
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        inside = np.zeros((h, w), dtype=bool)
        n = len(verts)
        for i in range(n):
            x1, y1 = verts[i]
            x2, y2 = verts[(i + 1) % n]
            cond = (y1 > vv) != (y2 > vv)
            denom = (y2 - y1) if abs(y2 - y1) > 1e-12 else 1e-12
            x_int = (x2 - x1) * (vv - y1) / denom + x1
            inside ^= cond & (uu < x_int)
        if not np.any(inside):
            raise ValueError(f'ROI {spec.name!r} polygon contains 0 pixels')
        return inside

    raise ValueError(f'Unsupported ROI kind={spec.kind!r}; expected "rect" or "polygon"')


def _pixel_2d_support_stats(valid_mask: np.ndarray) -> dict[str, Any]:
    """评估有效深度像素在图像平面内的二维支撑范围与协方差秩（识别单行/单列/斜线共线退化）。"""
    vs, us = np.nonzero(valid_mask)
    n = int(len(us))
    if n == 0:
        return {
            'valid_pixels': 0,
            'u_span_px': 0,
            'v_span_px': 0,
            'pixel_major_rms_px': 0.0,
            'pixel_minor_rms_px': 0.0,
            'pixel_aspect_ratio': 0.0,
        }
    u_span = int(us.max() - us.min())
    v_span = int(vs.max() - vs.min())
    if n < 2:
        major_rms, minor_rms = 0.0, 0.0
    else:
        uv = np.column_stack((us.astype(np.float64), vs.astype(np.float64)))
        uv_c = uv - uv.mean(axis=0)
        s2 = np.linalg.svd(uv_c, compute_uv=False)
        major_rms = float(s2[0] / math.sqrt(n))
        minor_rms = float(s2[1] / math.sqrt(n)) if len(s2) > 1 else 0.0
    aspect = (minor_rms / major_rms) if major_rms > 1e-12 else 0.0
    return {
        'valid_pixels': n,
        'u_span_px': u_span,
        'v_span_px': v_span,
        'pixel_major_rms_px': round(major_rms, 4),
        'pixel_minor_rms_px': round(minor_rms, 4),
        'pixel_aspect_ratio': round(aspect, 6),
    }


def _fit_plane_svd(points: np.ndarray) -> dict[str, Any]:
    """对给定三维点云做最小二乘 SVD 平面拟合，法向朝向相机原点（n_z <= 0），并保留三维主轴尺度。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 3:
        raise ValueError(f'Need at least 3 valid 3D points for plane fit, got {len(pts)}')
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    _, svals, vt = np.linalg.svd(centered, full_matrices=False)
    s_padded = np.zeros(3, dtype=np.float64)
    s_padded[:len(svals)] = svals
    principal_rms_mm = (s_padded / math.sqrt(len(pts))) * 1000.0
    aspect = float(principal_rms_mm[1] / principal_rms_mm[0]) if principal_rms_mm[0] > 1e-12 else 0.0

    normal = vt[-1].copy()
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    # Orient normal toward camera optical origin (dot(normal, centroid) <= 0; fallback n_z <= 0)
    if float(np.dot(normal, centroid)) > 0.0:
        normal = -normal
    signed_dist = centered @ normal
    abs_dist = np.abs(signed_dist)
    perp_dist_m = abs(float(np.dot(normal, centroid)))
    tilt_deg = math.degrees(math.acos(float(np.clip(abs(normal[2]), 0.0, 1.0))))
    return {
        'centroid_m': centroid,
        'normal': normal,
        'signed_dist_m': signed_dist,
        'principal_rms_mm': principal_rms_mm,
        'inplane_aspect_ratio': aspect,
        'origin_to_plane_perp_distance_m': perp_dist_m,
        'tilt_from_optical_z_deg': tilt_deg,
        'signed_mean_mm': float(signed_dist.mean()) * 1000.0,
        'rmse_mm': float(np.sqrt(np.mean(signed_dist ** 2))) * 1000.0,
        'mae_mm': float(np.mean(abs_dist)) * 1000.0,
        'p95_mm': float(np.percentile(abs_dist, 95)) * 1000.0,
        'max_mm': float(abs_dist.max()) * 1000.0,
    }


def _fit_plane_with_outlier_diagnostic(points: np.ndarray) -> dict[str, Any]:
    """同时给出全点原始 SVD 拟合与基于 MAD 的离群点诊断（不静默丢弃离群点）。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    raw = _fit_plane_svd(pts)

    # First pass: estimate robust plane via median-centered residual MAD or IRLS-lite (3 Huber/trimmed steps)
    inlier_mask = np.ones(len(pts), dtype=bool)
    robust_fit = raw
    for _ in range(3):
        res_all = np.abs((pts - robust_fit['centroid_m']) @ robust_fit['normal'])
        med = float(np.median(res_all))
        mad = float(np.median(np.abs(res_all - med)))
        sigma = 1.4826 * mad
        thresh_m = max(3.5 * sigma, 0.005)  # at least 5 mm so clean ~1 mm D435 noise is not over-trimmed
        new_mask = res_all <= thresh_m
        if int(new_mask.sum()) < 3 or np.array_equal(new_mask, inlier_mask):
            inlier_mask = new_mask if int(new_mask.sum()) >= 3 else inlier_mask
            break
        inlier_mask = new_mask
        robust_fit = _fit_plane_svd(pts[inlier_mask])

    res_final = np.abs((pts - robust_fit['centroid_m']) @ robust_fit['normal'])
    med_f = float(np.median(res_final))
    mad_f = float(np.median(np.abs(res_final - med_f)))
    thresh_m = max(3.5 * 1.4826 * mad_f, 0.005)
    inlier_mask = res_final <= thresh_m
    if int(inlier_mask.sum()) >= 3:
        inlier_fit = _fit_plane_svd(pts[inlier_mask])
    else:
        inlier_mask = np.ones(len(pts), dtype=bool)
        inlier_fit = raw

    outlier_count = int((~inlier_mask).sum())
    return {
        'raw_plane': {
            'centroid_m': [round(float(x), 6) for x in raw['centroid_m']],
            'normal_optical': [round(float(x), 6) for x in raw['normal']],
            'principal_rms_mm': [round(float(x), 4) for x in raw['principal_rms_mm']],
            'inplane_aspect_ratio': round(raw['inplane_aspect_ratio'], 6),
            'origin_to_plane_perp_distance_m': round(raw['origin_to_plane_perp_distance_m'], 6),
            'tilt_from_optical_z_deg': round(raw['tilt_from_optical_z_deg'], 4),
            'signed_mean_mm': round(raw['signed_mean_mm'], 4),
            'rmse_mm': round(raw['rmse_mm'], 4),
            'mae_mm': round(raw['mae_mm'], 4),
            'p95_mm': round(raw['p95_mm'], 4),
            'max_mm': round(raw['max_mm'], 4),
        },
        'robust_inlier_diagnostic': {
            'outlier_threshold_mm': round(thresh_m * 1000.0, 4),
            'outlier_count': outlier_count,
            'outlier_fraction': round(outlier_count / float(len(pts)), 6),
            'inlier_count': int(inlier_mask.sum()),
            'inlier_principal_rms_mm': [round(float(x), 4) for x in inlier_fit['principal_rms_mm']],
            'inlier_inplane_aspect_ratio': round(inlier_fit['inplane_aspect_ratio'], 6),
            'inlier_normal_optical': [round(float(x), 6) for x in inlier_fit['normal']],
            'inlier_origin_to_plane_perp_distance_m': round(inlier_fit['origin_to_plane_perp_distance_m'], 6),
            'inlier_tilt_from_optical_z_deg': round(inlier_fit['tilt_from_optical_z_deg'], 4),
            'inlier_rmse_mm': round(inlier_fit['rmse_mm'], 4),
            'inlier_p95_mm': round(inlier_fit['p95_mm'], 4),
        },
        '_raw_normal': raw['normal'],
        '_raw_centroid': raw['centroid_m'],
        '_raw_principal_rms_mm': raw['principal_rms_mm'],
        '_raw_aspect': raw['inplane_aspect_ratio'],
        '_inlier_normal': inlier_fit['normal'],
        '_inlier_centroid': inlier_fit['centroid_m'],
        '_inlier_principal_rms_mm': inlier_fit['principal_rms_mm'],
        '_inlier_aspect': inlier_fit['inplane_aspect_ratio'],
        '_inlier_p95_mm': inlier_fit['p95_mm'],
        '_inlier_mask': inlier_mask,
    }


def _sample_patch_3d_point_with_diagnostics(
    frame: RGBDFrame,
    uv: tuple[int, int],
    patch_radius_px: int,
    quality: MetrologyQualityConfig,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """采样端点邻域三维中位点并输出完整深度分层/跳变诊断（不参考任何已知参照长度）。"""
    u, v = int(uv[0]), int(uv[1])
    h, w = int(frame.depth_m.shape[0]), int(frame.depth_m.shape[1])
    if not (0 <= u < w and 0 <= v < h):
        raise ValueError(f'Endpoint pixel {uv} out of image bounds ({w}x{h})')
    if type(patch_radius_px) is not int or patch_radius_px < 0:
        raise ValueError(f'patch_radius_px must be a non-negative int, got {patch_radius_px!r}')
    r = patch_radius_px
    u0, u1 = max(0, u - r), min(w, u + r + 1)
    v0, v1 = max(0, v - r), min(h, v + r + 1)

    patch_depth_m = frame.depth_m[v0:v1, u0:u1].astype(np.float64, copy=False)
    patch_valid = frame.valid_depth_mask[v0:v1, u0:u1]
    total_px = int(patch_valid.size)
    valid_px = int(patch_valid.sum())
    center_valid = bool(frame.valid_depth_mask[v, u])
    center_depth_mm = round(float(frame.depth_m[v, u]) * 1000.0, 4) if center_valid else None

    # Local 3x3 context around center pixel (diagnostic warning for r==0 near depth cliffs)
    cu0, cu1 = max(0, u - 1), min(w, u + 2)
    cv0, cv1 = max(0, v - 1), min(h, v + 2)
    ctx_d = frame.depth_m[cv0:cv1, cu0:cu1].astype(np.float64, copy=False)
    ctx_v = frame.valid_depth_mask[cv0:cv1, cu0:cu1]
    ctx_max_step_mm: float | None = None
    if center_valid and int(ctx_v.sum()) >= 2:
        ctx_max_step_mm = round(float(np.max(np.abs(ctx_d[ctx_v] - float(frame.depth_m[v, u])))) * 1000.0, 4)

    if valid_px == 0:
        return None, {
            'uv': [u, v],
            'patch_radius_px': r,
            'valid_pixels': 0,
            'patch_pixels': total_px,
            'center_pixel_valid': center_valid,
            'center_depth_mm': center_depth_mm,
            'local_3x3_max_step_from_center_mm': ctx_max_step_mm,
            'depth_discontinuity_detected': False,
            'rejection_reasons': ['endpoint_patch_all_holes'],
        }

    mask = np.zeros((h, w), dtype=bool)
    mask[v0:v1, u0:u1] = True
    vm = mask & frame.valid_depth_mask
    pts = backproject(frame.depth_m, frame.intrinsics, vm)
    pt_med = np.median(pts, axis=0).astype(np.float64)

    z_mm = np.sort(patch_depth_m[patch_valid] * 1000.0)
    z_min = float(z_mm[0])
    z_max = float(z_mm[-1])
    z_p25 = float(np.percentile(z_mm, 25))
    z_med = float(np.median(z_mm))
    z_p75 = float(np.percentile(z_mm, 75))
    z_span = z_max - z_min
    z_iqr = z_p75 - z_p25
    max_sorted_gap = float(np.diff(z_mm).max()) if len(z_mm) >= 2 else 0.0

    # Max 4-connected adjacent pixel depth step inside sampling patch
    max_adj_step = 0.0
    if patch_depth_m.shape[0] > 1:
        v_pair = patch_valid[:-1, :] & patch_valid[1:, :]
        if np.any(v_pair):
            max_adj_step = max(
                max_adj_step,
                float(np.max(np.abs(patch_depth_m[1:, :][v_pair] - patch_depth_m[:-1, :][v_pair]))) * 1000.0,
            )
    if patch_depth_m.shape[1] > 1:
        h_pair = patch_valid[:, :-1] & patch_valid[:, 1:]
        if np.any(h_pair):
            max_adj_step = max(
                max_adj_step,
                float(np.max(np.abs(patch_depth_m[:, 1:][h_pair] - patch_depth_m[:, :-1][h_pair]))) * 1000.0,
            )

    center_vs_med = abs(center_depth_mm - z_med) if center_depth_mm is not None else None

    reasons: list[str] = []
    if r > 0:
        if z_span > quality.max_patch_depth_span_mm:
            reasons.append('patch_depth_span_exceeded')
        if max_sorted_gap > quality.max_patch_sorted_gap_mm:
            reasons.append('patch_bimodal_depth_gap')
        if max_adj_step > quality.max_patch_neighbor_step_mm:
            reasons.append('patch_adjacent_depth_cliff')
        if center_vs_med is not None and center_vs_med > quality.max_center_vs_median_diff_mm:
            reasons.append('center_vs_patch_median_jump')
        if (not center_valid) and z_span > quality.max_center_vs_median_diff_mm:
            reasons.append('center_pixel_hole_with_depth_spread')

    diag = {
        'uv': [u, v],
        'patch_radius_px': r,
        'valid_pixels': valid_px,
        'patch_pixels': total_px,
        'center_pixel_valid': center_valid,
        'center_depth_mm': center_depth_mm,
        'patch_z_min_mm': round(z_min, 4),
        'patch_z_p25_mm': round(z_p25, 4),
        'patch_z_median_mm': round(z_med, 4),
        'patch_z_p75_mm': round(z_p75, 4),
        'patch_z_max_mm': round(z_max, 4),
        'patch_z_span_mm': round(z_span, 4),
        'patch_z_iqr_mm': round(z_iqr, 4),
        'max_sorted_gap_mm': round(max_sorted_gap, 4),
        'max_neighbor_step_mm': round(max_adj_step, 4),
        'center_vs_median_diff_mm': round(center_vs_med, 4) if center_vs_med is not None else None,
        'local_3x3_max_step_from_center_mm': ctx_max_step_mm,
        'depth_discontinuity_detected': len(reasons) > 0,
        'rejection_reasons': reasons,
    }
    return pt_med, diag


def _draw_line(img: np.ndarray, p0: tuple[int, int], p1: tuple[int, int], color: tuple[int, int, int], thickness: int = 2) -> None:
    h, w = img.shape[:2]
    x0, y0 = int(p0[0]), int(p0[1])
    x1, y1 = int(p1[0]), int(p1[1])
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.round(np.linspace(x0, x1, steps + 1)).astype(int)
    ys = np.round(np.linspace(y0, y1, steps + 1)).astype(int)
    r = max(0, thickness // 2)
    for x, y in zip(xs, ys):
        xa, xb = max(0, x - r), min(w, x + r + 1)
        ya, yb = max(0, y - r), min(h, y + r + 1)
        img[ya:yb, xa:xb] = color


def _draw_crosshair(img: np.ndarray, p: tuple[int, int], color: tuple[int, int, int], size: int = 6) -> None:
    h, w = img.shape[:2]
    x, y = int(p[0]), int(p[1])
    img[max(0, y - 1):min(h, y + 2), max(0, x - size):min(w, x + size + 1)] = color
    img[max(0, y - size):min(h, y + size + 1), max(0, x - 1):min(w, x + 2)] = color


def _draw_roi_overlay(
    base_rgb: np.ndarray,
    roi_specs: Sequence[PlanarRoiSpec],
    roi_masks: Sequence[np.ndarray],
    length_specs: Sequence[LengthReferenceSpec],
) -> np.ndarray:
    canvas = np.array(base_rgb, dtype=np.uint8, copy=True)
    h, w = canvas.shape[:2]
    for idx, (spec, mask) in enumerate(zip(roi_specs, roi_masks)):
        color = _ROI_PALETTE[idx % len(_ROI_PALETTE)]
        # Light translucent tint inside ROI
        col_arr = np.asarray(color, dtype=np.float32)
        canvas[mask] = np.clip(canvas[mask].astype(np.float32) * 0.82 + col_arr * 0.18, 0, 255).astype(np.uint8)
        # Crisp border
        if spec.kind == 'rect' and spec.rect_uv is not None:
            u0, v0, u1, v1 = spec.rect_uv
            u1c, v1c = min(w - 1, u1 - 1), min(h - 1, v1 - 1)
            _draw_line(canvas, (u0, v0), (u1c, v0), color, thickness=2)
            _draw_line(canvas, (u1c, v0), (u1c, v1c), color, thickness=2)
            _draw_line(canvas, (u1c, v1c), (u0, v1c), color, thickness=2)
            _draw_line(canvas, (u0, v1c), (u0, v0), color, thickness=2)
        elif spec.kind == 'polygon' and spec.polygon_uv is not None:
            pts = [(int(round(u)), int(round(v))) for u, v in spec.polygon_uv]
            for i in range(len(pts)):
                _draw_line(canvas, pts[i], pts[(i + 1) % len(pts)], color, thickness=2)

    for idx, lspec in enumerate(length_specs):
        lcol = (255, 50, 50) if idx % 2 == 0 else (255, 255, 255)
        _draw_line(canvas, lspec.p1_uv, lspec.p2_uv, lcol, thickness=2)
        _draw_crosshair(canvas, lspec.p1_uv, (255, 255, 255), size=7)
        _draw_crosshair(canvas, lspec.p2_uv, (255, 255, 255), size=7)
        _draw_crosshair(canvas, lspec.p1_uv, lcol, size=5)
        _draw_crosshair(canvas, lspec.p2_uv, lcol, size=5)
    return canvas


def evaluate_camera_metrology_on_frames(
    audit: StrictCaptureAuditResult,
    frames: Sequence[tuple[RGBDFrame, dict[str, Any] | None]],
    *,
    roi_specs: Sequence[PlanarRoiSpec],
    length_specs: Sequence[LengthReferenceSpec] = (),
    frame_index: int = 0,
    max_temporal_frames: int = 20,
    overlay_out_path: str | Path | None = None,
    quality_config: MetrologyQualityConfig = MetrologyQualityConfig(),
) -> dict[str, Any]:
    """在已通过任务 A 严格验收的帧序列上执行平面与尺度量测并可选保存原图叠加 PNG。

    退化或歧义（共线/缺少二维支撑的 ROI、端点邻域前背景混合/深度跳变、端点偏离所在平面）
    保留原始测量值与完整诊断依据，但显式拒绝并提示重新选取区域，绝不依据已知参照长度反向修正。
    """
    require_audit_accepted(audit, capability='camera_optical_metrology')
    if not frames:
        raise ValueError('No audited frames provided for camera metrology')
    if not roi_specs:
        raise ValueError('At least one PlanarRoiSpec is required for camera metrology')
    if not (0 <= int(frame_index) < len(frames)):
        raise IndexError(f'frame_index={frame_index} out of range for {len(frames)} frames')

    inspected_frame = frames[int(frame_index)][0]
    h, w = int(inspected_frame.depth_m.shape[0]), int(inspected_frame.depth_m.shape[1])

    val_errs = validate_metrology_specs(roi_specs, length_specs, image_hw=(h, w))
    if val_errs:
        detail = '; '.join(f"{e['field']}({e['kind']}): {e['message']}" for e in val_errs)
        raise ValueError(f'Invalid metrology specification: {detail}')

    # Sample frame indices deterministically for temporal repeatability
    n_total = len(frames)
    if n_total <= max_temporal_frames:
        sample_idxs = list(range(n_total))
    else:
        stride = max(1, n_total // max(1, int(max_temporal_frames)))
        sample_idxs = sorted(set(range(0, n_total, stride)) | {int(frame_index), n_total - 1})

    roi_masks: list[np.ndarray] = []
    roi_results: dict[str, Any] = {}
    fitted_planes: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for spec in roi_specs:
        if spec.known_origin_to_plane_distance_m is not None:
            kd = spec.known_origin_to_plane_distance_m
            if isinstance(kd, bool) or not isinstance(kd, (int, float)) or not math.isfinite(float(kd)) or float(kd) <= 0.0:
                raise ValueError(f'PlanarRoiSpec {spec.name!r} known_origin_to_plane_distance_m must be finite > 0, got {kd!r}')
        mask = build_roi_mask(spec, h, w)
        roi_masks.append(mask)
        total_px = int(mask.sum())

        # Inspected frame analysis
        vm0 = mask & inspected_frame.valid_depth_mask
        valid_px0 = int(vm0.sum())
        hole_px0 = total_px - valid_px0
        px_support = _pixel_2d_support_stats(vm0)

        if valid_px0 < quality_config.min_roi_valid_pixels:
            raw_z_block = None
            if valid_px0 > 0:
                z_tmp = inspected_frame.depth_m[vm0].astype(np.float64)
                raw_z_block = {
                    'min': round(float(z_tmp.min()), 6),
                    'p50': round(float(np.median(z_tmp)), 6),
                    'max': round(float(z_tmp.max()), 6),
                    'span_mm': round(float(z_tmp.max() - z_tmp.min()) * 1000.0, 4),
                }
            roi_results[spec.name] = {
                'spec': asdict(spec),
                'status': 'insufficient_valid_depth',
                'measurement_reliable': False,
                'total_roi_pixels': total_px,
                'inspected_valid_pixels': valid_px0,
                'inspected_hole_pixels': hole_px0,
                'inspected_valid_fraction': round(valid_px0 / float(total_px), 6),
                'inspected_hole_fraction': round(hole_px0 / float(total_px), 6),
                'pixel_support_diagnostic': px_support,
                'optical_axis_z_m': raw_z_block,
                'rejection_reasons': [f'valid_pixels_lt_{quality_config.min_roi_valid_pixels}'],
                'action_hint_zh': f'ROI 有效深度像素数 ({valid_px0}) 少于最小二维支撑要求 ({quality_config.min_roi_valid_pixels})，请重新选取有效平面区域。',
            }
            continue

        pts0 = backproject(inspected_frame.depth_m, inspected_frame.intrinsics, vm0)
        z0 = pts0[:, 2].astype(np.float64)
        plane_info = _fit_plane_with_outlier_diagnostic(pts0)

        # Assess 2D spatial support & geometric rank (catches 1-row/1-col/collinear/needle/non-planar ROIs)
        raw_rms = plane_info['_raw_principal_rms_mm']
        inl_rms = plane_info['_inlier_principal_rms_mm']
        inl_mask_pts = plane_info['_inlier_mask']
        vm0_inlier = np.zeros_like(vm0)
        v_idx0, u_idx0 = np.nonzero(vm0)
        vm0_inlier[v_idx0[inl_mask_pts], u_idx0[inl_mask_pts]] = True
        inlier_px_support = _pixel_2d_support_stats(vm0_inlier)

        roi_reject_reasons: list[str] = []
        if px_support['pixel_minor_rms_px'] < quality_config.min_roi_pixel_minor_rms_px:
            roi_reject_reasons.append('pixel_2d_support_degenerate')
        if float(raw_rms[1]) < quality_config.min_roi_3d_minor_rms_mm:
            roi_reject_reasons.append('3d_plane_rank_deficient_minor_spread')
        if plane_info['_raw_aspect'] < quality_config.min_roi_inplane_aspect_ratio:
            roi_reject_reasons.append('3d_plane_inplane_aspect_degenerate')
        if inlier_px_support['pixel_minor_rms_px'] < quality_config.min_roi_pixel_minor_rms_px:
            roi_reject_reasons.append('inlier_pixel_2d_support_degenerate')
        if float(inl_rms[1]) < quality_config.min_roi_3d_minor_rms_mm:
            roi_reject_reasons.append('inlier_3d_plane_rank_deficient_minor_spread')
        if float(inl_rms[1]) > 1e-12 and (float(inl_rms[2]) / float(inl_rms[1])) >= quality_config.max_inlier_thickness_to_minor_span_ratio:
            roi_reject_reasons.append('inlier_nonplanar_thickness_comparable_to_span')
        if plane_info['robust_inlier_diagnostic']['outlier_fraction'] > quality_config.max_roi_outlier_fraction:
            roi_reject_reasons.append('roi_multilayer_or_excessive_outliers')

        if roi_reject_reasons:
            roi_results[spec.name] = {
                'spec': asdict(spec),
                'status': 'degenerate_roi_geometry',
                'measurement_reliable': False,
                'total_roi_pixels': total_px,
                'inspected_valid_pixels': valid_px0,
                'inspected_hole_pixels': hole_px0,
                'inspected_valid_fraction': round(valid_px0 / float(total_px), 6),
                'inspected_hole_fraction': round(hole_px0 / float(total_px), 6),
                'pixel_support_diagnostic': px_support,
                'inlier_pixel_support_diagnostic': inlier_px_support,
                'optical_axis_z_m': {
                    'min': round(float(z0.min()), 6),
                    'p05': round(float(np.percentile(z0, 5)), 6),
                    'p50': round(float(np.percentile(z0, 50)), 6),
                    'p95': round(float(np.percentile(z0, 95)), 6),
                    'max': round(float(z0.max()), 6),
                    'span_mm': round(float(z0.max() - z0.min()) * 1000.0, 4),
                    'std_mm': round(float(z0.std()) * 1000.0, 4),
                },
                'raw_unreliable_plane_diagnostic': {
                    'raw_plane': plane_info['raw_plane'],
                    'robust_inlier_diagnostic': plane_info['robust_inlier_diagnostic'],
                },
                'rejection_reasons': roi_reject_reasons,
                'action_hint_zh': (
                    'ROI 缺少可靠的二维平面支撑（如单行/共线/极狭长区域或跨越非平面跳变），'
                    '拟合平面法向与 RMSE 退化不可信，已保留原始诊断值并拒绝作为有效平面量测；请重新选取二维平面区域。'
                ),
            }
            continue

        fitted_planes[spec.name] = (
            plane_info['_inlier_normal'],
            plane_info['_inlier_centroid'],
            float(plane_info['_inlier_p95_mm']),
        )

        # Temporal analysis across sampled frames
        valid_fracs: list[float] = []
        hole_fracs: list[float] = []
        perp_dists_m: list[float] = []
        raw_rmses_mm: list[float] = []
        depth_stack: list[np.ndarray] = []
        valid_stack: list[np.ndarray] = []

        for sidx in sample_idxs:
            fr = frames[sidx][0]
            vm = mask & fr.valid_depth_mask
            vfrac = float(vm.sum()) / float(total_px)
            valid_fracs.append(vfrac)
            hole_fracs.append(1.0 - vfrac)
            depth_stack.append(fr.depth_m[mask])
            valid_stack.append(fr.valid_depth_mask[mask])
            if int(vm.sum()) >= quality_config.min_roi_valid_pixels:
                p_i = backproject(fr.depth_m, fr.intrinsics, vm)
                pf = _fit_plane_svd(p_i)
                if float(pf['principal_rms_mm'][1]) >= quality_config.min_roi_3d_minor_rms_mm:
                    perp_dists_m.append(pf['origin_to_plane_perp_distance_m'])
                    raw_rmses_mm.append(pf['rmse_mm'])

        temporal: dict[str, Any] = {
            'n_frames_sampled': len(sample_idxs),
            'valid_fraction_min': round(min(valid_fracs), 6),
            'valid_fraction_median': round(float(np.median(valid_fracs)), 6),
            'valid_fraction_max': round(max(valid_fracs), 6),
            'hole_fraction_min': round(min(hole_fracs), 6),
            'hole_fraction_median': round(float(np.median(hole_fracs)), 6),
            'hole_fraction_max': round(max(hole_fracs), 6),
        }
        if len(sample_idxs) >= 2:
            d_arr = np.stack(depth_stack, axis=0)
            v_arr = np.stack(valid_stack, axis=0)
            always_v = np.all(v_arr, axis=0)
            temporal['always_valid_pixels'] = int(always_v.sum())
            temporal['always_valid_fraction'] = round(float(always_v.mean()), 6)
            if np.any(always_v):
                pstd = d_arr[:, always_v].std(axis=0) * 1000.0
                temporal['pixel_depth_temporal_std_median_mm'] = round(float(np.median(pstd)), 4)
                temporal['pixel_depth_temporal_std_p95_mm'] = round(float(np.percentile(pstd, 95)), 4)
            else:
                temporal['pixel_depth_temporal_std_median_mm'] = None
                temporal['pixel_depth_temporal_std_p95_mm'] = None
            temporal['frame_plane_perp_distance_std_mm'] = (
                round(float(np.std(perp_dists_m)) * 1000.0, 4) if len(perp_dists_m) >= 2 else None
            )
            temporal['frame_plane_perp_distance_span_mm'] = (
                round(float(max(perp_dists_m) - min(perp_dists_m)) * 1000.0, 4) if len(perp_dists_m) >= 2 else None
            )
            temporal['frame_plane_rmse_median_mm'] = (
                round(float(np.median(raw_rmses_mm)), 4) if raw_rmses_mm else None
            )
            temporal['frame_plane_rmse_max_mm'] = (
                round(float(max(raw_rmses_mm)), 4) if raw_rmses_mm else None
            )
        else:
            temporal['note'] = 'single_frame_capture'

        # Known perpendicular distance check (if provided)
        if spec.known_origin_to_plane_distance_m is not None:
            known_d = float(spec.known_origin_to_plane_distance_m)
            meas_d = plane_info['robust_inlier_diagnostic']['inlier_origin_to_plane_perp_distance_m']
            perp_ref = {
                'status': 'measured_against_reference',
                'known_distance_m': round(known_d, 6),
                'measured_inlier_perp_distance_m': round(meas_d, 6),
                'signed_error_mm': round((meas_d - known_d) * 1000.0, 4),
                'abs_error_mm': round(abs(meas_d - known_d) * 1000.0, 4),
                'relative_error_pct': round(((meas_d - known_d) / known_d) * 100.0, 4) if known_d > 0 else None,
            }
        else:
            perp_ref = {
                'status': 'unmeasured_no_physical_reference',
                'known_distance_m': None,
                'signed_error_mm': None,
                'abs_error_mm': None,
                'relative_error_pct': None,
            }

        roi_results[spec.name] = {
            'spec': asdict(spec),
            'status': 'ok',
            'measurement_reliable': True,
            'total_roi_pixels': total_px,
            'inspected_valid_pixels': valid_px0,
            'inspected_hole_pixels': hole_px0,
            'inspected_valid_fraction': round(valid_px0 / float(total_px), 6),
            'inspected_hole_fraction': round(hole_px0 / float(total_px), 6),
            'pixel_support_diagnostic': px_support,
            'optical_axis_z_m': {
                'min': round(float(z0.min()), 6),
                'p05': round(float(np.percentile(z0, 5)), 6),
                'p50': round(float(np.percentile(z0, 50)), 6),
                'p95': round(float(np.percentile(z0, 95)), 6),
                'max': round(float(z0.max()), 6),
                'span_mm': round(float(z0.max() - z0.min()) * 1000.0, 4),
                'std_mm': round(float(z0.std()) * 1000.0, 4),
            },
            'point_to_plane': {
                'raw_plane': plane_info['raw_plane'],
                'robust_inlier_diagnostic': plane_info['robust_inlier_diagnostic'],
                'known_origin_distance_comparison': perp_ref,
            },
            'temporal_repeatability': temporal,
        }

    # Evaluate optional 3D length references (strictly WITHOUT using known_length_m to alter/filter measurements!)
    length_results: dict[str, Any] = {}
    for lspec in length_specs:
        if lspec.known_length_m is not None:
            kl = lspec.known_length_m
            if isinstance(kl, bool) or not isinstance(kl, (int, float)) or not math.isfinite(float(kl)) or float(kl) <= 0.0:
                raise ValueError(f'LengthReferenceSpec {lspec.name!r} known_length_m must be finite > 0, got {kl!r}')
        if lspec.roi_name is not None and lspec.roi_name not in roi_results:
            raise ValueError(f'LengthReferenceSpec {lspec.name!r} references unknown roi_name={lspec.roi_name!r}')

        p1, d1 = _sample_patch_3d_point_with_diagnostics(inspected_frame, lspec.p1_uv, lspec.patch_radius_px, quality_config)
        p2, d2 = _sample_patch_3d_point_with_diagnostics(inspected_frame, lspec.p2_uv, lspec.patch_radius_px, quality_config)
        px_dist = math.hypot(lspec.p2_uv[0] - lspec.p1_uv[0], lspec.p2_uv[1] - lspec.p1_uv[1])
        if p1 is None or p2 is None:
            length_results[lspec.name] = {
                'spec': asdict(lspec),
                'status': 'endpoint_depth_missing',
                'measurement_reliable': False,
                'p1_valid_pixels': d1['valid_pixels'],
                'p1_patch_pixels': d1['patch_pixels'],
                'p2_valid_pixels': d2['valid_pixels'],
                'p2_patch_pixels': d2['patch_pixels'],
                'p1_patch_diagnostic': d1,
                'p2_patch_diagnostic': d2,
                'pixel_distance_px': round(px_dist, 3),
                'measured_3d_length_mm': None,
                'raw_measured_3d_length_mm': None,
                'scale_error_status': 'unmeasurable_endpoint_hole',
                'rejection_reasons': [f'p1:{r}' for r in d1['rejection_reasons']] + [f'p2:{r}' for r in d2['rejection_reasons']],
                'action_hint_zh': '端点邻域无有效深度（空洞），无法计算三维长度，请重新选取有效深度端点。',
            }
            continue

        len_3d_m = float(np.linalg.norm(p2 - p1))
        z_diff_mm = abs(float(p2[2] - p1[2])) * 1000.0
        plane_proj_mm: float | None = None
        p1_plane_dist_mm: float | None = None
        p2_plane_dist_mm: float | None = None
        plane_tol_mm: float | None = None

        patch_reject_reasons: list[str] = (
            [f'p1:{r}' for r in d1['rejection_reasons']]
            + [f'p2:{r}' for r in d2['rejection_reasons']]
        )
        plane_reject_reasons: list[str] = []
        attached_roi_unusable = False

        if lspec.roi_name is not None:
            if lspec.roi_name not in fitted_planes:
                attached_roi_unusable = True
                plane_reject_reasons.append(f'attached_roi_unusable:{lspec.roi_name}')
            else:
                n_pl, c_pl, inl_p95_mm = fitted_planes[lspec.roi_name]
                plane_tol_mm = max(
                    quality_config.min_endpoint_plane_tol_mm,
                    quality_config.endpoint_plane_p95_multiplier * inl_p95_mm,
                )
                p1_plane_dist_mm = abs(float(np.dot(p1 - c_pl, n_pl))) * 1000.0
                p2_plane_dist_mm = abs(float(np.dot(p2 - c_pl, n_pl))) * 1000.0
                p1_pr = p1 - float(np.dot(p1 - c_pl, n_pl)) * n_pl
                p2_pr = p2 - float(np.dot(p2 - c_pl, n_pl)) * n_pl
                plane_proj_mm = round(float(np.linalg.norm(p2_pr - p1_pr)) * 1000.0, 4)
                if p1_plane_dist_mm > plane_tol_mm:
                    plane_reject_reasons.append('p1_off_attached_roi_plane')
                if p2_plane_dist_mm > plane_tol_mm:
                    plane_reject_reasons.append('p2_off_attached_roi_plane')

        warnings_zh: list[str] = []
        if lspec.patch_radius_px == 0:
            for ptag, pdiag in (('p1', d1), ('p2', d2)):
                cstep = pdiag.get('local_3x3_max_step_from_center_mm')
                if cstep is not None and cstep > quality_config.max_patch_neighbor_step_mm:
                    warnings_zh.append(
                        f'注意：单像素端点 {ptag}={pdiag["uv"]} 紧邻 {cstep:.1f} mm 深度跳变（3x3 邻域），单像素采点对亚像素边缘定位高度敏感。'
                    )

        # Temporal length jitter across sampled frames (track reliable vs ambiguous frames)
        frame_lens_mm: list[float] = []
        ambiguous_frames = 0
        for sidx in sample_idxs:
            fr = frames[sidx][0]
            q1, qd1 = _sample_patch_3d_point_with_diagnostics(fr, lspec.p1_uv, lspec.patch_radius_px, quality_config)
            q2, qd2 = _sample_patch_3d_point_with_diagnostics(fr, lspec.p2_uv, lspec.patch_radius_px, quality_config)
            if q1 is not None and q2 is not None:
                if qd1['depth_discontinuity_detected'] or qd2['depth_discontinuity_detected']:
                    ambiguous_frames += 1
                frame_lens_mm.append(float(np.linalg.norm(q2 - q1)) * 1000.0)

        all_reject_reasons = patch_reject_reasons + plane_reject_reasons
        if patch_reject_reasons:
            item_status = 'ambiguous_endpoint_depth_discontinuity'
            reliable = False
            action_hint = (
                '端点采样邻域内存在前背景混合或深度跳变（已保留原始测量值与邻域深度统计，禁止按已知尺长反向修正或解释为相机尺度误差）；'
                '请向目标平面内部收缩端点或减小边缘混叠后重新量测。'
            )
        elif attached_roi_unusable:
            item_status = 'attached_roi_unusable'
            reliable = False
            action_hint = f'线段关联平面 ROI {lspec.roi_name!r} 本身退化或无效，无法验证端点与所在平面一致性，请重新选取有效 ROI。'
        elif plane_reject_reasons:
            item_status = 'ambiguous_endpoint_off_roi_plane'
            reliable = False
            action_hint = (
                '端点三维位置显著偏离关联 ROI 拟合平面（可能落到背景或遮挡物上），'
                '已保留原始测量值并拒绝作为有效尺长量测；请重新选取位于目标平面内的端点。'
            )
        else:
            item_status = 'ok'
            reliable = True
            action_hint = ''

        if not reliable:
            scale_cmp = {
                'scale_error_status': 'unreliable_ambiguous_endpoint_reselect',
                'known_length_mm': round(float(lspec.known_length_m) * 1000.0, 4) if lspec.known_length_m is not None else None,
                'signed_error_mm': None,
                'abs_error_mm': None,
                'relative_error_pct': None,
                'implied_scale_factor': None,
            }
        elif lspec.known_length_m is not None:
            known_m = float(lspec.known_length_m)
            err_mm = (len_3d_m - known_m) * 1000.0
            scale_cmp = {
                'scale_error_status': 'measured_against_reference',
                'known_length_mm': round(known_m * 1000.0, 4),
                'signed_error_mm': round(err_mm, 4),
                'abs_error_mm': round(abs(err_mm), 4),
                'relative_error_pct': round(((len_3d_m - known_m) / known_m) * 100.0, 4),
                'implied_scale_factor': round(len_3d_m / known_m, 6),
            }
        else:
            scale_cmp = {
                'scale_error_status': 'unmeasured_no_caliper_reference',
                'known_length_mm': None,
                'signed_error_mm': None,
                'abs_error_mm': None,
                'relative_error_pct': None,
                'implied_scale_factor': None,
            }

        length_results[lspec.name] = {
            'spec': asdict(lspec),
            'status': item_status,
            'measurement_reliable': reliable,
            'p1_valid_pixels': d1['valid_pixels'],
            'p1_patch_pixels': d1['patch_pixels'],
            'p2_valid_pixels': d2['valid_pixels'],
            'p2_patch_pixels': d2['patch_pixels'],
            'p1_patch_diagnostic': d1,
            'p2_patch_diagnostic': d2,
            'p1_to_roi_plane_mm': round(p1_plane_dist_mm, 4) if p1_plane_dist_mm is not None else None,
            'p2_to_roi_plane_mm': round(p2_plane_dist_mm, 4) if p2_plane_dist_mm is not None else None,
            'roi_plane_consistency_tol_mm': round(plane_tol_mm, 4) if plane_tol_mm is not None else None,
            'p1_optical_m': [round(float(x), 6) for x in p1],
            'p2_optical_m': [round(float(x), 6) for x in p2],
            'pixel_distance_px': round(px_dist, 3),
            'measured_3d_length_m': round(len_3d_m, 6),
            'measured_3d_length_mm': round(len_3d_m * 1000.0, 4),
            'raw_measured_3d_length_mm': round(len_3d_m * 1000.0, 4),
            'plane_projected_3d_length_mm': plane_proj_mm,
            'optical_z_diff_mm': round(z_diff_mm, 4),
            'rejection_reasons': all_reject_reasons,
            'action_hint_zh': action_hint,
            'warnings_zh': warnings_zh,
            'temporal_repeatability': {
                'n_valid_frames': len(frame_lens_mm),
                'n_ambiguous_patch_frames': ambiguous_frames,
                'n_sampled_frames': len(sample_idxs),
                'length_median_mm': round(float(np.median(frame_lens_mm)), 4) if frame_lens_mm else None,
                'length_std_mm': round(float(np.std(frame_lens_mm)), 4) if len(frame_lens_mm) >= 2 else None,
                'length_span_mm': round(float(max(frame_lens_mm) - min(frame_lens_mm)), 4) if len(frame_lens_mm) >= 2 else None,
            },
            **scale_cmp,
        }

    overlay_written: str | None = None
    if overlay_out_path is not None:
        rgb_ov = _draw_roi_overlay(inspected_frame.rgb, roi_specs, roi_masks, length_specs)
        depth_rgb, _, _ = depth_to_colormap_rgb(inspected_frame.depth_m, inspected_frame.valid_depth_mask)
        depth_ov = _draw_roi_overlay(depth_rgb, roi_specs, roi_masks, length_specs)
        sep = np.full((h, 4, 3), 240, dtype=np.uint8)
        panel = np.concatenate([rgb_ov, sep, depth_ov], axis=1)
        out_p = Path(overlay_out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(encode_rgb_png_bytes(panel))
        overlay_written = str(out_p.resolve())

    unreliable_rois = [k for k, v in roi_results.items() if v.get('status') != 'ok']
    unreliable_lengths = [k for k, v in length_results.items() if v.get('status') != 'ok']
    all_reliable = (len(unreliable_rois) == 0 and len(unreliable_lengths) == 0)
    has_ref_measured = (
        any(
            v.get('status') == 'ok'
            and (v.get('point_to_plane') or {}).get('known_origin_distance_comparison', {}).get('status') == 'measured_against_reference'
            for v in roi_results.values()
        )
        or any(
            v.get('status') == 'ok' and v.get('scale_error_status') == 'measured_against_reference'
            for v in length_results.values()
        )
    )

    return {
        'status': 'ok' if all_reliable else 'unusable_or_ambiguous',
        'all_measurements_reliable': all_reliable,
        'unreliable_rois': unreliable_rois,
        'unreliable_length_references': unreliable_lengths,
        'has_physical_reference_measured': has_ref_measured,
        'capture_dir': audit.capture_dir,
        'data_origin': audit.data_origin,
        'record_format': audit.record_format,
        'optical_frame': audit.optical_frame,
        'inspected_frame_index': int(frame_index),
        'frame_count': audit.frame_count,
        'quality_config': asdict(quality_config),
        'geometry_quantity_definitions_zh': GEOMETRY_QUANTITY_DEFINITIONS_ZH,
        'rois': roi_results,
        'length_references': length_results,
        'overlay_png_path': overlay_written,
    }


def run_camera_metrology(
    capture_dir: str | Path,
    *,
    roi_specs: Sequence[PlanarRoiSpec],
    length_specs: Sequence[LengthReferenceSpec] = (),
    data_origin: str,
    frame_index: int = 0,
    max_temporal_frames: int = 20,
    overlay_out_path: str | Path | None = None,
    audit_config: StrictAuditConfig = StrictAuditConfig(),
    quality_config: MetrologyQualityConfig = MetrologyQualityConfig(),
) -> tuple[StrictCaptureAuditResult, dict[str, Any]]:
    """端到端入口：先执行任务 A 严格验收，验收通过才执行任务 B 平面与尺度量测。"""
    audit, frames = load_audited_capture_frames(
        capture_dir, data_origin=data_origin, config=audit_config
    )
    require_audit_accepted(audit, capability='camera_optical_metrology')
    metrology = evaluate_camera_metrology_on_frames(
        audit,
        frames,
        roi_specs=roi_specs,
        length_specs=length_specs,
        frame_index=frame_index,
        max_temporal_frames=max_temporal_frames,
        overlay_out_path=overlay_out_path,
        quality_config=quality_config,
    )
    return audit, metrology


__all__ = [
    'GEOMETRY_QUANTITY_DEFINITIONS_ZH',
    'MetrologyQualityConfig',
    'PlanarRoiSpec',
    'LengthReferenceSpec',
    'validate_metrology_specs',
    'build_roi_mask',
    'evaluate_camera_metrology_on_frames',
    'run_camera_metrology',
]
