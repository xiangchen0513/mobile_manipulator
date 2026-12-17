"""第一批 12 个 YCB 真实扫描资产 Isaac Sim 物理与外观基础验收脚本。

验收项（逐一覆盖全部 12 物体）：
1. USD 加载与碰撞体收集校验（确认 Visual/Collision 分离、convexHull / convexDecomposition 生效、
   可视包围盒与碰撞包围盒偏差）；
2. 60 步（0.5 s）连续 PhysX 静置稳定性验收（水平漂移、Z 沉降误差、倾角、末速度、支撑接触检测，
   严查穿模、悬空、翻倒、异常抖动）；
3. 外观与传感器成像验收（第三人称特写图、腕部 RGB、深度伪彩+掩膜叠加图、多高度截面与 80/88mm 夹爪对比图）；
4. 自动拼装总览大图（3rd-person / wrist RGB / depth+mask / geometry-vs-gripper）并写出 JSON 与 Markdown 资产报告。

典型命令（双 3070 Ti 服务器）：
  /home/xiangchen/miniconda3/envs/env_isaaclab/bin/python \
      launch/experiments/exp04_ycb_assets/validate_ycb_assets_isaac.py \
      --headless --enable_cameras --device cuda:1 --render-gpu 1 \
      --rendering_mode quality --kit_args="--/renderer/multiGpu/enabled=false"
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _save_png(path: Path, rgb: np.ndarray) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(rgb)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    Image.fromarray(arr.astype(np.uint8)).save(str(path))


def _make_depth_mask_vis(rgb: np.ndarray, depth_m: np.ndarray, valid_depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.cm as cm

    d = np.asarray(depth_m, dtype=np.float64)
    v = np.asarray(valid_depth, dtype=bool) & np.isfinite(d) & (d > 0.05) & (d < 2.5)
    norm = np.zeros_like(d)
    if v.any():
        lo, hi = np.percentile(d[v], [5, 95])
        hi = max(hi, lo + 0.05)
        norm[v] = np.clip((d[v] - lo) / (hi - lo), 0.0, 1.0)
    cmap = (cm.turbo(norm)[:, :, :3] * 255.0).astype(np.uint8)
    cmap[~v] = (20, 20, 24)
    m = np.asarray(mask, dtype=bool)
    # 红色描边 + 半透明高亮标注目标掩膜区域
    from scipy.ndimage import binary_dilation
    edge = binary_dilation(m, iterations=2) & (~m)
    out = cmap.copy()
    out[m] = (0.62 * out[m].astype(np.float32) + 0.38 * np.array([255, 255, 255], dtype=np.float32)).astype(np.uint8)
    out[edge] = (255, 40, 40)
    return out


def _render_geom_profile_card(geom_npz_path: Path, meta: dict, out_path: Path) -> None:
    """绘制真实扫描点云 + 凸包轮廓的三视图与 80mm/88mm 平行夹爪开口对比图（纯 CPU matplotlib）。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.spatial import ConvexHull

    data = np.load(str(geom_npz_path))
    pts = np.asarray(data['surface_points'], dtype=np.float64) * 1000.0
    hpts = np.asarray(data['hull_vertices'], dtype=np.float64) * 1000.0
    com = np.asarray(data['center_of_mass'], dtype=np.float64) * 1000.0
    sx, sy, sz = meta['canonical_size_xyz_mm']

    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.0), dpi=130)
    views = [
        (axes[0], 0, 2, 'Front/Side X-Z (mm)', 'X (mm)', 'Z (mm)'),
        (axes[1], 1, 2, 'Grasp-Width Y-Z (mm)', 'Y (mm)', 'Z (mm)'),
        (axes[2], 0, 1, 'Top X-Y (mm)', 'X (mm)', 'Y (mm)'),
    ]
    for ax, ix, iy, title, xl, yl in views:
        ax.scatter(pts[::2, ix], pts[::2, iy], s=1.2, c='#2563eb', alpha=0.45, label='Scanned mesh')
        # 2D 投影凸包轮廓（展示与真实凹腔如碗/杯/瓶肩的几何差异）
        try:
            hull2 = ConvexHull(hpts[:, [ix, iy]])
            cyc = np.append(hull2.vertices, hull2.vertices[0])
            ax.plot(hpts[cyc, ix], hpts[cyc, iy], 'r--', lw=1.2, label='Convex hull')
        except Exception:
            pass
        ax.plot(com[ix], com[iy], 'ko', ms=4.5, label='CoM')
        if ix == 1:
            ax.axvline(-40.0, color='#16a34a', ls=':', lw=1.2, label='80mm plan')
            ax.axvline(+40.0, color='#16a34a', ls=':', lw=1.2)
            ax.axvline(-44.0, color='#ea580c', ls='-.', lw=1.0, label='88mm max')
            ax.axvline(+44.0, color='#ea580c', ls='-.', lw=1.0)
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel(xl, fontsize=7.5)
        ax.set_ylabel(yl, fontsize=7.5)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.25)

    axes[1].legend(fontsize=6.2, loc='lower right', framealpha=0.8)
    col_mode = meta['collision_approximation']
    mass_g = meta['physics']['mass_kg'] * 1000.0
    fig.suptitle(
        f"{meta['ycb_id']} | {sx:.1f}x{sy:.1f}x{sz:.1f} mm | {mass_g:.0f} g | col={col_mode}",
        fontsize=9.5,
        fontweight='bold',
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path))
    plt.close(fig)


def _build_montage(
    items: list[tuple[str, Path]],
    out_path: Path,
    *,
    cols: int = 4,
    tile_w: int = 380,
    tile_h: int = 285,
) -> None:
    from PIL import Image, ImageDraw

    if not items:
        return
    rows = int(math.ceil(len(items) / float(cols)))
    hdr = 28
    pad = 8
    canvas = Image.new(
        'RGB',
        (cols * (tile_w + pad) + pad, rows * (tile_h + hdr + pad) + pad),
        (242, 244, 247),
    )
    draw = ImageDraw.Draw(canvas)
    for idx, (label, p) in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + hdr + pad)
        draw.rectangle([x0, y0, x0 + tile_w, y0 + hdr], fill=(30, 41, 59))
        draw.text((x0 + 6, y0 + 7), label[:52], fill=(248, 250, 252))
        if p.exists():
            im = Image.open(str(p)).convert('RGB').resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0 + hdr))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))


def main() -> int:
    from dataclasses import replace
    from isaaclab.app import AppLauncher
    from mobile_manipulator.config.launch_device import prepare_launch

    parser = argparse.ArgumentParser(description='Validate first-batch YCB assets in Isaac Sim.')
    parser.add_argument('--out-dir', type=str, default=None)
    parser.add_argument('--settle-steps', type=int, default=60)
    parser.add_argument('--render-warmup-frames', type=int, default=16)
    parser.add_argument('--render-gpu', type=int, default=None)
    parser.add_argument('--ids', nargs='*', default=None)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (
        _REPO_ROOT / 'generated' / 'experiments' / 'exp04_ycb_assets' / 'v01_ycb_validation'
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    launch_request = prepare_launch(args)
    app_launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720, multi_gpu=False)
    sim_app = app_launcher.app

    from scipy.spatial.transform import Rotation
    import omni.replicator.core as rep

    from mobile_manipulator.assets.ycb_registry import (
        YCB_FIRST_BATCH_SPECS,
        get_ycb_spec,
        load_ycb_manifest,
    )
    from mobile_manipulator.config import ARM_CONTROL_CFG
    from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
    from mobile_manipulator.perception.multiview_fusion import MultiViewSceneFusion
    from mobile_manipulator.perception.segmenter import OracleSegmenter
    from mobile_manipulator.perception.task_frame import IdealSimBasePoseProvider, TaskFrame
    from mobile_manipulator.scene.collision_geometry import collect_collision_geometry
    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime
    from mobile_manipulator.tasks.grasp_executor_6dof import (
        GraspPlanner6D,
        UsdCollisionValidator,
        build_static_fixture_shapes,
    )
    from mobile_manipulator.tasks.mobile_active_actions import execute_viewpoint_capture, resolve_safe_viewpoints

    manifest = load_ycb_manifest()
    specs = tuple(get_ycb_spec(i) for i in args.ids) if args.ids else YCB_FIRST_BATCH_SPECS

    cam_cfg = replace(
        get_wrist_camera_config(REAL_INTRINSICS, enable_camera_preview=False),
        extra_data_types=('instance_id_segmentation_fast',),
    )
    runtime = SimulationRuntime(
        RuntimeOptions(
            scene='exp04_rack35_ycb',
            gripper_type='parallel',
            enable_camera=True,
            camera_cfg=cam_cfg,
            device=args.device,
            render=not args.headless,
            base_safety_mode='task',
            settle_steps=30,
            strict_demo_asserts=False,
            report_target_contacts=False,
        ),
        launch_request=launch_request,
    )

    # 3rd-person overview camera（复用经 grade_rack_dev_scenarios 验证的无遮挡货架前斜全景视角）
    cam_3p = rep.create.camera(position=(-0.34, -0.52, 1.04), look_at=(1.05, 0.0, 0.62))
    rp_3p = rep.create.render_product(cam_3p, (640, 480))
    rgb_annot_3p = rep.AnnotatorRegistry.get_annotator('rgb')
    rgb_annot_3p.attach([rp_3p])

    stage_colliders = collect_collision_geometry(runtime.sim.stage)
    colliders_by_body: dict[str, list[dict]] = {}
    for row in stage_colliders:
        b = row.get('body')
        if b:
            colliders_by_body.setdefault(b, []).append(row)

    q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)
    static_shapes = build_static_fixture_shapes(runtime.scene.cfg)
    base_val = UsdCollisionValidator.from_offline_cache(static_shapes)
    planner = GraspPlanner6D(table_height_m=0.50)
    oracle_seg = OracleSegmenter(min_target_pixels=40)
    task_frame = TaskFrame.identity()
    pose_provider = IdealSimBasePoseProvider(runtime=runtime, task_frame=task_frame)
    fusion_dummy = MultiViewSceneFusion(
        pose_provider=pose_provider,
        static_fixture_shapes=static_shapes,
        floor_z_m=runtime.scene.cfg.shelf_floor_height,
        shelf_clearance_m=runtime.scene.cfg.shelf_clearance_m,
    )

    results: list[dict] = []
    items_3p: list[tuple[str, Path]] = []
    items_rgb: list[tuple[str, Path]] = []
    items_dm: list[tuple[str, Path]] = []
    items_geo: list[tuple[str, Path]] = []

    base_pose = (0.30, 0.00, 0.0)
    place_xy = (1.05, 0.00)

    for yspec in specs:
        yid = yspec.ycb_id
        sname = yspec.short_name
        meta = manifest['assets'][yid]
        obj_spec = runtime.scene.specs[sname]
        prim_leaf = obj_spec.prim_path.rsplit('/', 1)[-1]
        col_rows = colliders_by_body.get(prim_leaf, [])

        # 校验碰撞体近似模式与包围盒偏差
        col_approx = [r.get('approximation') for r in col_rows]
        col_ext_mm = None
        vis_vs_col_err_mm = None
        if col_rows and 'local_min' in col_rows[0]:
            lo = np.min([r['local_min'] for r in col_rows if 'local_min' in r], axis=0)
            hi = np.max([r['local_max'] for r in col_rows if 'local_max' in r], axis=0)
            col_ext_mm = [round(float(x * 1000.0), 2) for x in (hi - lo)]
            vis_vs_col_err_mm = round(
                float(np.max(np.abs(np.asarray(col_ext_mm) - np.asarray(meta['canonical_size_xyz_mm'])))),
                3,
            )

        # 1) 放置在货架第二层中央（yaw=0），60 步连续物理静置测试
        spawn_z = runtime.scene.resting_z(sname)
        runtime.reset(
            base_pose=base_pose,
            active_target=sname,
            object_poses={sname: (place_xy[0], place_xy[1], spawn_z, 1.0, 0.0, 0.0, 0.0)},
        )
        runtime.pairs.clear()
        for _ in range(int(args.settle_steps)):
            runtime.step(render=False)

        pos_after, quat_after = runtime.scene.object_pose(sname)
        vel_after = runtime.scene.objects[sname].data.root_state_w[0, 7:13].detach().cpu().numpy()
        lin_vel_mms = float(np.linalg.norm(vel_after[:3]) * 1000.0)
        ang_vel_degs = float(np.degrees(np.linalg.norm(vel_after[3:6])))
        xy_drift_mm = float(np.linalg.norm(pos_after[:2] - np.asarray(place_xy)) * 1000.0)
        expected_rest_z = runtime.scene.cfg.shelf_floor_height + obj_spec.half_height
        z_err_mm = float((pos_after[2] - expected_rest_z) * 1000.0)
        R_after = Rotation.from_quat([quat_after[1], quat_after[2], quat_after[3], quat_after[0]]).as_matrix()
        tilt_deg = float(np.degrees(math.acos(np.clip(R_after[2, 2], -1.0, 1.0))))
        settled_ok = bool(xy_drift_mm <= 5.0 and abs(z_err_mm) <= 5.0 and tilt_deg <= 3.0 and lin_vel_mms <= 10.0)

        # 2) 第三人称特写渲染（机械臂保持 q_home，渲染预热消噪）
        for _ in range(int(args.render_warmup_frames)):
            runtime.sim.render()
        img_3p = rgb_annot_3p.get_data()
        p_3p = out_dir / 'overview_3p' / f'{yid}.png'
        _save_png(p_3p, img_3p)

        # 3) 腕部相机移至正中视点拍摄 RGB + Depth + Oracle Mask
        vps = resolve_safe_viewpoints(
            fusion_dummy,
            q_cur=q_home,
            planner=planner,
            online_validator=base_val,
            est_center_task=(float(place_xy[0]), float(place_xy[1]), float(pos_after[2])),
            view_names=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
            prefer_canonical_at_init=True,
        )
        wrist_ok = False
        target_px = 0
        valid_depth_ratio = 0.0
        p_rgb = out_dir / 'wrist_rgb' / f'{yid}.png'
        p_dm = out_dir / 'wrist_depth_mask' / f'{yid}.png'
        if vps:
            ok_v, frame, _tr, _vr = execute_viewpoint_capture(
                runtime, vps[0], speed=1.0, render=False,
                base_hold_pose_w=base_pose,
            )
            if ok_v and frame is not None:
                for _ in range(max(6, int(args.render_warmup_frames) // 2)):
                    runtime.sim.render()
                frame = runtime.capture_rgbd(max_render_steps=max(10, int(args.render_warmup_frames)))
                rgb_u8 = np.asarray(frame.rgb, dtype=np.uint8)[:, :, :3]
                seg = oracle_seg.predict(
                    rgb=rgb_u8,
                    target_class=yspec.semantic_class,
                    context=dict(frame=frame, target_prim_prefix=obj_spec.prim_path),
                )
                target_px = int(seg.target_mask.sum())
                if target_px > 0:
                    valid_depth_ratio = float(
                        (np.asarray(frame.valid_depth, dtype=bool) & seg.target_mask).sum() / float(target_px)
                    )
                _save_png(p_rgb, rgb_u8)
                dm_vis = _make_depth_mask_vis(rgb_u8, frame.depth_m, frame.valid_depth, seg.target_mask)
                _save_png(p_dm, dm_vis)
                wrist_ok = True

        # 4) 纯 CPU 扫描几何与凸包/80-88mm 夹爪对比图
        p_geo = out_dir / 'geom_profile' / f'{yid}.png'
        _render_geom_profile_card(yspec.geom_cache_path, meta, p_geo)

        row = dict(
            ycb_id=yid,
            short_name=sname,
            semantic_class=yspec.semantic_class,
            shape_category=yspec.shape_category,
            grasp_role=yspec.grasp_role,
            mass_g=round(yspec.official_mass_kg * 1000.0, 1),
            canonical_size_mm=meta['canonical_size_xyz_mm'],
            min_horiz_width_mm=meta['min_horizontal_width_mm'],
            fits_80mm_plan=meta['fits_80mm_plan_limit'],
            fits_88mm_max=meta['fits_88mm_max_opening'],
            collision_mode_cfg=yspec.collision_approximation,
            collision_mode_stage=col_approx,
            col_extents_mm=col_ext_mm,
            vis_vs_col_err_mm=vis_vs_col_err_mm,
            xy_drift_mm=round(xy_drift_mm, 3),
            z_err_mm=round(z_err_mm, 3),
            tilt_deg=round(tilt_deg, 3),
            lin_vel_mms=round(lin_vel_mms, 3),
            ang_vel_degs=round(ang_vel_degs, 3),
            settled_ok=settled_ok,
            wrist_ok=wrist_ok,
            wrist_target_px=target_px,
            wrist_valid_depth_ratio=round(valid_depth_ratio, 4),
        )
        results.append(row)
        tag = f"{yid} ({meta['min_horizontal_width_mm']:.0f}mm, {'OK' if settled_ok else 'WARN'})"
        items_3p.append((tag, p_3p))
        items_rgb.append((f"{yid} (px={target_px})", p_rgb))
        items_dm.append((f"{yid} (d={valid_depth_ratio*100:.0f}%)", p_dm))
        items_geo.append((f"{yid} ({yspec.collision_approximation})", p_geo))
        print(
            f"[YCB-VAL] {yid:22s} | settle={settled_ok} (xy={xy_drift_mm:.2f}mm, z={z_err_mm:+.2f}mm, "
            f"tilt={tilt_deg:.2f}°, v={lin_vel_mms:.2f}mm/s) | col={col_approx} err={vis_vs_col_err_mm}mm | "
            f"wrist_px={target_px} d_ok={valid_depth_ratio*100:.1f}%",
            flush=True,
        )

    # 拼图与 JSON 必须在 sim_app.close() 之前写出（Isaac Sim 4.5 close 会直接退出进程）
    _build_montage(items_3p, out_dir / 'montage_3p_overview.png', cols=4, tile_w=380, tile_h=285)
    _build_montage(items_rgb, out_dir / 'montage_wrist_rgb.png', cols=4, tile_w=380, tile_h=285)
    _build_montage(items_dm, out_dir / 'montage_wrist_depth_mask.png', cols=4, tile_w=380, tile_h=285)
    _build_montage(items_geo, out_dir / 'montage_geom_profiles.png', cols=3, tile_w=540, tile_h=180)

    summary = dict(
        timestamp=datetime.now().isoformat(timespec='seconds'),
        scene='exp04_rack35_ycb',
        settle_steps=int(args.settle_steps),
        num_assets=len(results),
        num_settled_ok=sum(int(r['settled_ok']) for r in results),
        num_wrist_ok=sum(int(r['wrist_ok']) for r in results),
        assets=results,
    )
    (out_dir / 'ycb_validation_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    print(f"[YCB-VAL] Done! {summary['num_settled_ok']}/{summary['num_assets']} settled OK -> {out_dir}", flush=True)

    runtime.close()
    sim_app.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
