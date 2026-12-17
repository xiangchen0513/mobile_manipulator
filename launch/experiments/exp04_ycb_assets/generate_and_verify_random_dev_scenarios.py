"""第六部分：可复现随机货架开发场景（30–50 任务）生成、Isaac Sim 静置/观测验证与可视化拼图脚本。

规范：
1. 保持 Exp04 v0.1 原有 20 任务冻结与 H1–H4 封存；
2. 严禁依据 B5 或任何策略输赢筛选保留场景；
3. 生成场景配置 JSON 清单、第三人称全景拼图、腕部首帧拼图、场景几何与观测统计、剔除原因分布。

典型命令：
  /home/xiangchen/miniconda3/envs/env_isaaclab/bin/python \
      launch/experiments/exp04_ycb_assets/generate_and_verify_random_dev_scenarios.py \
      --scene exp04_rack35_ycb --num-scenarios 36 --seed 20261217 \
      --headless --enable_cameras --device cuda:1 --render-gpu 1 \
      --rendering_mode balanced --kit_args="--/renderer/multiGpu/enabled=false"
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.perception.multiview_fusion import MultiViewSceneFusion
from mobile_manipulator.perception.segmenter import OracleSegmenter
from mobile_manipulator.perception.task_frame import IdealSimBasePoseProvider, TaskFrame
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_static_fixture_shapes,
)
from mobile_manipulator.tasks.mobile_active_actions import execute_viewpoint_capture, resolve_safe_viewpoints
from mobile_manipulator.tasks.mobile_baselines import reset_shelf_scenario
from mobile_manipulator.tasks.randomized_shelf_scenarios import (
    RandomShelfGenConfig,
    generate_randomized_shelf_scenarios,
    save_randomized_scenarios_json,
)


def _save_png(path: Path, rgb: np.ndarray) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    Image.fromarray(arr).save(str(path))


def _build_montage(items: list[tuple[str, Path]], out_path: Path, *, cols: int = 6, tile_w: int = 300, tile_h: int = 225) -> None:
    from PIL import Image, ImageDraw
    if not items:
        return
    rows = int(math.ceil(len(items) / float(cols)))
    hdr = 24
    pad = 6
    canvas = Image.new('RGB', (cols * (tile_w + pad) + pad, rows * (tile_h + hdr + pad) + pad), (242, 244, 247))
    draw = ImageDraw.Draw(canvas)
    for idx, (lbl, p) in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + hdr + pad)
        draw.rectangle([x0, y0, x0 + tile_w, y0 + hdr], fill=(30, 41, 59))
        draw.text((x0 + 4, y0 + 5), lbl[:44], fill=(248, 250, 252))
        if p.exists():
            im = Image.open(str(p)).convert('RGB').resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0 + hdr))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))


def main() -> int:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description='Generate and visually/physically verify randomized shelf dev scenarios.')
    parser.add_argument('--scene', type=str, default='exp04_rack35_ycb')
    parser.add_argument('--num-scenarios', type=int, default=36)
    parser.add_argument('--seed', type=int, default=20261217)
    parser.add_argument('--out-dir', type=str, default=None)
    parser.add_argument('--save-config-json', type=str, default=None)
    parser.add_argument('--render-gpu', type=int, default=None)
    parser.add_argument('--render-warmup-frames', type=int, default=8)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (
        ROOT / 'generated' / 'experiments' / 'exp04_random_dev' / f'rand_{args.scene}_s{args.seed}_n{args.num_scenarios}'
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 纯 CPU 无偏随机场景生成
    gen_cfg = RandomShelfGenConfig(
        scene_name=args.scene,
        seed=int(args.seed),
        num_scenarios=int(args.num_scenarios),
        max_attempts=max(600, int(args.num_scenarios) * 25),
    )
    scenarios, metas, stats = generate_randomized_shelf_scenarios(gen_cfg)
    cfg_json_path = Path(args.save_config_json) if args.save_config_json else (out_dir / 'random_scenarios_manifest.json')
    save_randomized_scenarios_json(cfg_json_path, scenarios, metas, stats)
    print(
        f"[RAND-DEV] Generated {len(scenarios)}/{args.num_scenarios} scenarios in {stats['total_attempts']} attempts "
        f"| rejects={stats['reject_counts']} -> {cfg_json_path}",
        flush=True,
    )

    # 2) Isaac Sim 静置、首帧可见性与 3p/腕部拼图验收
    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720, multi_gpu=False)
    app = launcher.app

    import omni.replicator.core as rep
    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime

    cam_cfg = replace(
        get_wrist_camera_config(REAL_INTRINSICS, enable_camera_preview=False),
        extra_data_types=('instance_id_segmentation_fast',),
    )
    runtime = SimulationRuntime(
        RuntimeOptions(
            device=args.device,
            gripper_type='parallel',
            scene=args.scene,
            enable_camera=True,
            camera_cfg=cam_cfg,
            render=not args.headless,
            base_safety_mode='task',
            settle_steps=35,
            strict_demo_asserts=False,
            report_target_contacts=False,
        ),
        launch_request=launch_request,
    )

    ov_cam = rep.create.camera(position=(-0.34, -0.52, 1.04), look_at=(1.05, 0.0, 0.62))
    ov_rp = rep.create.render_product(ov_cam, (640, 480))
    ov_annot = rep.AnnotatorRegistry.get_annotator('rgb')
    ov_annot.attach([ov_rp])

    q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)
    static_shapes = build_static_fixture_shapes(runtime.scene.cfg)
    static_val = UsdCollisionValidator.from_offline_cache(static_shapes)
    planner = GraspPlanner6D(table_height_m=runtime.scene.cfg.shelf_floor_height)
    oracle_raw = OracleSegmenter(min_target_pixels=1)
    task_frame = TaskFrame.identity()
    pose_provider = IdealSimBasePoseProvider(runtime=runtime, task_frame=task_frame)
    fusion_dummy = MultiViewSceneFusion(
        pose_provider=pose_provider,
        static_fixture_shapes=static_shapes,
        floor_z_m=runtime.scene.cfg.shelf_floor_height,
        shelf_clearance_m=runtime.scene.cfg.shelf_clearance_m,
    )

    obs_rows: list[dict] = []
    items_3p: list[tuple[str, Path]] = []
    items_wrist: list[tuple[str, Path]] = []

    try:
        for sc, meta in zip(scenarios, metas):
            expected_xy = {nm: np.array([ox, oy], dtype=np.float64) for nm, (ox, oy, _) in sc.active_objects.items()}
            reset_shelf_scenario(runtime, sc, render=False, settle_steps=45)

            max_drift_mm = 0.0
            for nm, p_exp in expected_xy.items():
                p_act, _ = runtime.scene.object_pose(nm)
                max_drift_mm = max(max_drift_mm, float(np.linalg.norm(p_act[:2] - p_exp) * 1000.0))

            for _ in range(int(args.render_warmup_frames)):
                runtime.sim.render()
            p_3p = out_dir / 'overview_3p' / f'{meta.index:03d}_{sc.scenario_id}.png'
            _save_png(p_3p, ov_annot.get_data())

            vps = resolve_safe_viewpoints(
                fusion_dummy,
                q_cur=q_home,
                planner=planner,
                online_validator=static_val,
                est_center_task=None,
                view_names=(sc.view_sequence[0], 'SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
                prefer_canonical_at_init=True,
            )
            raw_px = 0
            valid_pts = 0
            p_w = out_dir / 'wrist_first' / f'{meta.index:03d}_{sc.scenario_id}.png'
            if vps:
                ok_v, frame, _tr, _vr = execute_viewpoint_capture(
                    runtime, vps[0], speed=2.2, render=False, base_hold_pose_w=sc.base_pose,
                )
                if ok_v and frame is not None:
                    frame = runtime.capture_rgbd(max_render_steps=max(6, int(args.render_warmup_frames)))
                    rgb = np.asarray(frame.rgb, dtype=np.uint8)[:, :, :3]
                    _save_png(p_w, rgb)
                    seg = oracle_raw.predict(
                        rgb=rgb,
                        target_class=sc.target_class,
                        context=dict(frame=frame, target_prim_prefix=runtime.scene.specs[sc.target_object].prim_path),
                    )
                    raw_px = int(seg.target_mask.sum())
                    valid_pts = int((np.asarray(frame.valid_depth, dtype=bool) & seg.target_mask).sum())

            row = dict(
                **asdict(meta),
                max_settle_xy_drift_mm=round(max_drift_mm, 2),
                settle_stable=bool(max_drift_mm <= 6.0),
                init_raw_target_px=raw_px,
                init_valid_depth_pts=valid_pts,
                init_detected_100px=bool(raw_px >= 100),
            )
            obs_rows.append(row)
            short_t = sc.target_object.replace('ycb_', '')[:14]
            items_3p.append((f"#{meta.index:02d} {short_t} n={meta.num_neighbors} d={max_drift_mm:.1f}mm", p_3p))
            items_wrist.append((f"#{meta.index:02d} {short_t} px={raw_px}", p_w))
            print(
                f"[RAND #{meta.index:02d}/{len(scenarios)}] {sc.scenario_id} | fam={meta.layout_family} "
                f"| drift={max_drift_mm:.2f}mm | px={raw_px} (pts={valid_pts})",
                flush=True,
            )

        _build_montage(items_3p, out_dir / 'montage_random_3p.png', cols=6, tile_w=300, tile_h=225)
        _build_montage(items_wrist, out_dir / 'montage_random_wrist.png', cols=6, tile_w=300, tile_h=225)

        summary = dict(
            timestamp=datetime.now().isoformat(timespec='seconds'),
            scene=args.scene,
            seed=int(args.seed),
            generation_stats=stats,
            num_verified=len(obs_rows),
            num_settle_stable=sum(int(r['settle_stable']) for r in obs_rows),
            num_detected_100px=sum(int(r['init_detected_100px']) for r in obs_rows),
            num_zero_px=sum(int(r['init_raw_target_px'] == 0) for r in obs_rows),
            family_counts={
                fam: sum(int(r['layout_family'] == fam) for r in obs_rows)
                for fam in sorted({r['layout_family'] for r in obs_rows})
            },
            target_counts={
                t: sum(int(r['target_object'] == t) for r in obs_rows)
                for t in sorted({r['target_object'] for r in obs_rows})
            },
            scenarios=obs_rows,
        )
        (out_dir / 'random_verification_summary.json').write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )
        print(
            f"[RAND-DEV] Done! settle_stable={summary['num_settle_stable']}/{summary['num_verified']}, "
            f"det100px={summary['num_detected_100px']}/{summary['num_verified']}, zero_px={summary['num_zero_px']} -> {out_dir}",
            flush=True,
        )
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        return 1
    finally:
        runtime.close()
        app.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
