"""任务 2B.1–2B.2：VGN 官方预训练模型、SHA256 校验、合成桌面参考场景 TSDF 推理与夹爪帧 (+38mm 指根偏移) 单测。

运行方式：
    PYTHONPATH="$PWD" "$HOME/miniconda3/envs/env_curobo/bin/python" -B \
    launch/experiments/exp05_vgn/verify_vgn_upstream_and_adapter.py
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.perception.grasp_interface import (
    GRIPPER_CONVENTIONS,
    GraspObservationInput,
    GripperFrameAdapter,
    check_adapted_grasp_online_collisions,
)
from mobile_manipulator.perception.vgn_grasp_generator import (
    DEFAULT_VGN_WEIGHTS_PATH,
    VGNPretrainedGraspGenerator,
)
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPlanner6D


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _render_synthetic_box_on_table(
    box_center_w: np.ndarray,
    box_size_xyz: np.ndarray,
    floor_z_m: float,
    cam_pos_w: np.ndarray,
    look_at_w: np.ndarray,
    *,
    width: int = 320,
    height: int = 240,
    fx: float = 305.0,
    fy: float = 305.0,
) -> SimpleNamespace:
    """用解析射线求交渲染一个放在桌面上的刚体方盒深度图（模拟 VGN 原仓顶斜视深度输入）。"""
    z_axis = look_at_w - cam_pos_w
    z_axis = z_axis / np.linalg.norm(z_axis)
    up_hint = np.array([0.0, 0.0, 1.0]) if abs(z_axis[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(z_axis, up_hint)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)  # ROS optical: +x right, +y down, +z forward
    y_axis /= np.linalg.norm(y_axis)

    T_w_opt = np.eye(4, dtype=np.float64)
    T_w_opt[:3, 0], T_w_opt[:3, 1], T_w_opt[:3, 2], T_w_opt[:3, 3] = x_axis, y_axis, z_axis, cam_pos_w

    cx, cy = 0.5 * width, 0.5 * height
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)  # z_c = 1 对应深度即 t
    dirs_w = dirs_c @ T_w_opt[:3, :3].T  # (H, W, 3)

    # 1) 桌面平面 z = floor_z_m
    dz = dirs_w[:, :, 2]
    t_plane = np.where(dz < -1e-6, (floor_z_m - cam_pos_w[2]) / np.where(dz < -1e-6, dz, -1.0), np.inf)
    t_plane = np.where(t_plane > 0.05, t_plane, np.inf)

    # 2) AABB 盒子求交
    lo = box_center_w - 0.5 * box_size_xyz
    hi = box_center_w + 0.5 * box_size_xyz
    inv_d = 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1e-9)
    t0 = (lo[None, None, :] - cam_pos_w[None, None, :]) * inv_d
    t1 = (hi[None, None, :] - cam_pos_w[None, None, :]) * inv_d
    tmin = np.max(np.minimum(t0, t1), axis=-1)
    tmax = np.min(np.maximum(t0, t1), axis=-1)
    hit_box = (tmax >= np.maximum(tmin, 0.05))
    t_box = np.where(hit_box, np.maximum(tmin, 0.05), np.inf)

    depth_m = np.minimum(t_plane, t_box)
    valid = np.isfinite(depth_m) & (depth_m < 2.0)
    depth_f32 = np.where(valid, depth_m, 0.0).astype(np.float32)

    # 重建目标点云（仅命盒子的像素）
    box_mask = hit_box & (t_box <= t_plane + 1e-6) & valid
    pts_c_box = dirs_c[box_mask] * depth_f32[box_mask, None]
    pts_w_box = pts_c_box @ T_w_opt[:3, :3].T + cam_pos_w[None, :]
    return SimpleNamespace(
        depth_m=depth_f32,
        valid_depth=valid,
        K=K,
        T_world_optical=T_w_opt,
        box_points_w=pts_w_box,
    )


def main() -> int:
    w_path = DEFAULT_VGN_WEIGHTS_PATH
    sha = _sha256(w_path)
    print(f'[OK] VGN weights: {w_path}')
    print(f'[OK] SHA256: {sha}')

    gen = VGNPretrainedGraspGenerator(weights_path=w_path, device='cuda', qual_threshold=0.90, max_width_m=0.075)
    n_params = sum(p.numel() for p in gen.net.parameters())
    print(f'[OK] VGN source verified: {gen.vgn_src_file} | ConvNet params={n_params:,} | device={gen.device}')

    # 构造标准 VGN 参考合成输入：50x50x80 mm 方盒立在 z=0.50m 桌面，3 个半球顶斜视角 (theta=30°, r=0.55m)
    floor_z = 0.50
    box_size = np.array([0.050, 0.050, 0.080], dtype=np.float64)
    box_center = np.array([1.05, 0.00, floor_z + 0.5 * box_size[2]], dtype=np.float64)
    views = []
    pts_list = []
    r = 0.55
    theta = math.radians(30.0)
    for phi_deg in (180.0, 130.0, 230.0):
        phi = math.radians(phi_deg)
        cam_p = np.array([
            box_center[0] + r * math.sin(theta) * math.cos(phi),
            box_center[1] + r * math.sin(theta) * math.sin(phi),
            floor_z + r * math.cos(theta),
        ], dtype=np.float64)
        vf = _render_synthetic_box_on_table(box_center, box_size, floor_z, cam_p, box_center)
        views.append(vf)
        pts_list.append(vf.box_points_w)
    target_pts = np.vstack(pts_list)

    obs = GraspObservationInput(
        target_points_w=target_pts,
        obstacle_points_w=np.empty((0, 3), dtype=np.float64),
        base_pose_w=(0.28, 0.0, 0.0),
        floor_z_m=floor_z,
        est_geometry=None,
    )

    rep = gen.infer_from_saved_views(views, obs, qual_threshold=0.90, max_width_m=0.075)
    print(
        f'[SYNTHETIC REF] qual_max={rep.qual_vol_max:.4f} raw={rep.n_raw_grasps} '
        f'target_assoc={rep.n_target_associated} timings={rep.timings_ms}'
    )
    assert rep.n_raw_grasps > 0, 'VGN produced 0 raw grasps on standard synthetic box!'
    assert rep.n_target_associated > 0, 'Target association lost all grasps on synthetic box!'

    # 核验 GripperFrameAdapter（含 +38mm 指根偏移修正）与平台碰撞审计
    adapter = GripperFrameAdapter()
    planner = GraspPlanner6D(table_height_m=floor_z)
    conv = GRIPPER_CONVENTIONS['vgn_giga_panda']
    print(f'[CONVENTION] vgn_giga_panda: origin_type={conv.origin_type}, offset={conv.origin_to_grasp_center_m*1000:.1f}mm, '
          f'app={conv.approach_axis}, cls={conv.closing_axis}')

    n_col_ok = 0
    best_preview = []
    for prop in rep.target_proposals_world[:10]:
        ad = adapter.adapt(prop, obs, planner=planner)
        ca = check_adapted_grasp_online_collisions(ad.grasp, obs) if (ad.adapted_ok and ad.l1_ok and ad.grasp) else {'ok': False, 'reject_reason': ad.l1_reason}
        if ca['ok']:
            n_col_ok += 1
        gc = np.asarray(ad.world_grasp_center) if ad.world_grasp_center else np.zeros(3)
        center_dist_mm = float(np.linalg.norm(gc - box_center) * 1000.0)
        best_preview.append(dict(
            cid=prop.candidate_id,
            score=round(float(prop.raw_quality_score or 0.0), 4),
            pred_width_mm=round(prop.predicted_width_m * 1000.0, 1),
            adapted_gc_w=[round(float(v), 4) for v in gc],
            dist_to_true_box_center_mm=round(center_dist_mm, 1),
            l1_ok=ad.l1_ok,
            col_ok=ca['ok'],
            col_reason=ca.get('reject_reason', ''),
            expected_clamp_pts=ca.get('expected_clamping_target_points', 0),
        ))

    for row in best_preview[:5]:
        print(' ', row)
    print(f'[OK] Adapted & online-collision-passed on synthetic ref: {n_col_ok}/{min(10, len(rep.target_proposals_world))}')
    assert n_col_ok > 0, 'Adapted VGN grasps failed online gripper collision check on simple box!'

    out_dir = ROOT / 'generated' / 'experiments' / 'exp05_vgn'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'vgn_upstream_sanity_verification.json').write_text(
        json.dumps(dict(
            vgn_source_path=str(gen.vgn_src_file),
            weights_path=str(w_path),
            weights_sha256=sha,
            convnet_params=n_params,
            tsdf_meta=rep.tsdf_meta,
            qual_vol_max=rep.qual_vol_max,
            n_raw_grasps=rep.n_raw_grasps,
            n_target_associated=rep.n_target_associated,
            n_top10_col_ok=n_col_ok,
            top5_adapted=best_preview[:5],
        ), indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    print(f'[DONE] Sanity verification saved -> {out_dir / "vgn_upstream_sanity_verification.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
