"""M2B-3 独立合成语义分割数据集采集脚本（完全独立于 M2B-1 17 帧历史缓存）。

随机化维度：
1. 场景：开放桌面（exp03a_table50）与 35 cm 受限货架（exp03a5_shelf35）独立分批采集；
2. 物体组合与空间布局：随机激活 0..4 个物体（包含空桌/空货架、单物体、多物体与刻意构造的前置局部遮挡），
   随机化平面坐标 (x, y) 与偏航角 yaw；
3. 底盘与腕部观察视角：随机化底盘位姿 (x, y, yaw) 并通过离线 IK + USD 碰撞校验采样无碰多角度腕部观察位姿；
4. 物体材质颜色与场景光照：每帧实时扰动各物体/桌板/货架顶板 PreviewSurface diffuseColor（HSV 大范围随机化）
   以及 /World/Light 平行光强度、色温与入射角度。

用法：
  /home/xiangchen/miniconda3/envs/env_isaaclab/bin/python \
    launch/experiments/exp03b_observed_grasp_candidates/collect_m2b3_synth_data.py \
    --scene tabletop --num-frames 100 --seed 2026 --headless
  /home/xiangchen/miniconda3/envs/env_isaaclab/bin/python \
    launch/experiments/exp03b_observed_grasp_candidates/collect_m2b3_synth_data.py \
    --scene shelf35 --num-frames 80 --seed 2027 --headless
"""
from __future__ import annotations

import argparse
import colorsys
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG
from mobile_manipulator.perception.segmenter import (
    SEMANTIC_CLASS_NAMES,
    instance_id_to_semantic_label_map,
)
from mobile_manipulator.scene.multi_object_scene import EXP03A_DEFAULT_OBJECTS
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_grasp_rotation,
    build_static_fixture_shapes,
)

# 仅作辅助随机视角采样的锚点（配合大范围 IK 穹顶采样与随机扰动）
ANCHOR_VIEW_Q: dict[str, tuple[tuple[float, ...], ...]] = {
    'tabletop': (
        (-0.129, -0.792, -0.970,  0.122,  0.913, -0.159),
        (-0.878, -0.142, -1.495,  0.982,  1.577, -1.492),
        (-0.175, -0.255, -0.282, -0.204, -1.050,  0.106),
        ( 0.016, -0.855, -0.325,  0.411, -0.086, -0.400),
    ),
    'shelf35': (
        (-0.109, -0.597, -0.756,  0.548,  0.167, -1.607),
        (-0.430, -0.363, -0.556, -0.693, -0.703, -0.488),
    ),
}

NOMINAL_OBJECT_COLORS: dict[str, tuple[float, float, float]] = {
    s.name: tuple(float(c) for c in s.color) for s in EXP03A_DEFAULT_OBJECTS
}
NOMINAL_TABLE_COLOR = (0.48, 0.32, 0.18)
NOMINAL_SHELF_COLOR = (0.55, 0.55, 0.58)


def _yaw_quat_wxyz(yaw_deg: float) -> tuple[float, float, float, float]:
    half = 0.5 * math.radians(float(yaw_deg))
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _jitter_hsv_color(
    rgb: tuple[float, float, float],
    rng: np.random.Generator,
    *,
    dh: float = 0.075,
    ds_range: tuple[float, float] = (0.60, 1.35),
    dv_range: tuple[float, float] = (0.55, 1.35),
    near_nominal_prob: float = 0.15,
) -> tuple[float, float, float]:
    h, s, v = colorsys.rgb_to_hsv(*rgb)
    if rng.random() < near_nominal_prob:
        h2 = (h + float(rng.uniform(-0.015, 0.015))) % 1.0
        s2 = float(np.clip(s * rng.uniform(0.92, 1.08), 0.04, 1.0))
        v2 = float(np.clip(v * rng.uniform(0.92, 1.08), 0.10, 0.96))
    else:
        h2 = (h + float(rng.uniform(-dh, dh))) % 1.0
        s2 = float(np.clip(s * rng.uniform(*ds_range), 0.05, 1.0))
        v2 = float(np.clip(v * rng.uniform(*dv_range), 0.12, 0.96))
    r, g, b = colorsys.hsv_to_rgb(h2, s2, v2)
    return (round(float(r), 4), round(float(g), 4), round(float(b), 4))


def _collect_diffuse_shaders(stage, root_path: str) -> list:
    from pxr import Usd, UsdShade
    prim = stage.GetPrimAtPath(root_path)
    if not prim or not prim.IsValid():
        return []
    shaders = []
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdShade.Shader):
            sh = UsdShade.Shader(p)
            inp = sh.GetInput('diffuseColor')
            if inp:
                shaders.append(inp)
    return shaders


def _set_shaders_color(shader_inputs: list, rgb: tuple[float, float, float]):
    from pxr import Gf
    vec = Gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2]))
    for inp in shader_inputs:
        inp.Set(vec)


def _randomize_distant_light(stage, rng: np.random.Generator) -> dict:
    from pxr import Gf, UsdGeom, UsdLux
    from scipy.spatial.transform import Rotation
    prim = stage.GetPrimAtPath('/World/Light')
    if not prim or not prim.IsValid():
        return {}
    light = UsdLux.DistantLight(prim)
    intensity = float(rng.uniform(1600.0, 4800.0))
    color = (
        float(rng.uniform(0.88, 1.04)),
        float(rng.uniform(0.90, 1.04)),
        float(rng.uniform(0.86, 1.05)),
    )
    rx = float(rng.uniform(-45.0, -5.0))
    ry = float(rng.uniform(-40.0, 40.0))
    rz = float(rng.uniform(-30.0, 30.0))
    light.GetIntensityAttr().Set(intensity)
    light.GetColorAttr().Set(Gf.Vec3f(*color))
    # 使用 xformOp:orient 四元数设置平行光方向，兼容 Isaac Lab 默认 XformOp 栈（零警告）
    xformable = UsdGeom.Xformable(prim)
    orient_op = None
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeOrient:
            orient_op = op
            break
    if orient_op is None:
        orient_op = xformable.AddOrientOp()
    qx, qy, qz, qw = Rotation.from_euler('xyz', [rx, ry, rz], degrees=True).as_quat()
    if orient_op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble:
        orient_op.Set(Gf.Quatd(float(qw), Gf.Vec3d(float(qx), float(qy), float(qz))))
    else:
        orient_op.Set(Gf.Quatf(float(qw), Gf.Vec3f(float(qx), float(qy), float(qz))))
    return dict(
        intensity=round(intensity, 1),
        color=[round(c, 3) for c in color],
        rotate_xyz_deg=[round(rx, 1), round(ry, 1), round(rz, 1)],
    )


def _sample_collision_free_view_q(
    scene_mode: str,
    base_pose: tuple[float, float, float],
    look_target_xyz: np.ndarray,
    planner: GraspPlanner6D,
    static_validator: UsdCollisionValidator,
    rng: np.random.Generator,
) -> np.ndarray | None:
    """采样无碰腕部相机观察构型：70% 随机空间穹顶 IK，30% 锚点大幅扰动。"""
    anchors = ANCHOR_VIEW_Q[scene_mode]
    q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)

    # 模式 A：随机穹顶位置 + Look-at IK（确保覆盖远超 M2B-1 固定 6 视角的多样观察角与距离）
    if rng.random() < 0.72:
        for _ in range(28):
            bx, by, _ = base_pose
            if scene_mode == 'shelf35':
                px = float(np.clip(bx + rng.uniform(0.18, 0.44), 0.42, 0.78))
                py = float(np.clip(by + rng.uniform(-0.26, 0.26), -0.34, 0.34))
                pz = float(rng.uniform(0.55, 0.71))
            else:
                px = float(np.clip(bx + rng.uniform(0.16, 0.46), 0.42, 0.80))
                py = float(np.clip(by + rng.uniform(-0.30, 0.30), -0.38, 0.38))
                pz = float(rng.uniform(0.55, 0.86))
            p_eef = np.array([px, py, pz], dtype=np.float64)
            z_dir = look_target_xyz - p_eef
            dist = float(np.linalg.norm(z_dir))
            if dist < 0.22 or dist > 0.95:
                continue
            z_dir /= dist
            # 相机大致保持水平正立（带随机滚转扰动 ±22°）
            roll = math.radians(float(rng.uniform(-22.0, 22.0)))
            up_w = np.array([0.0, math.sin(roll), math.cos(roll)], dtype=np.float64)
            closing = np.cross(up_w, z_dir)
            if float(np.linalg.norm(closing)) < 0.2:
                continue
            R_eef = build_grasp_rotation(z_dir, closing)
            goal_p_arm, goal_R_arm = planner._world_to_arm(base_pose, p_eef, R_eef)
            seed = np.asarray(anchors[int(rng.integers(0, len(anchors)))], dtype=np.float64)
            q_sol, ok, _, _ = planner.ik.solve(goal_p_arm, goal_R_arm, seed, max_iter=120)
            if not ok:
                q_sol, ok, _, _ = planner.ik.solve(goal_p_arm, goal_R_arm, q_home, max_iter=120)
            if not ok:
                continue
            val = static_validator.check_path(
                q_sol, q_sol, base_pose, {},
                external_clearance_m=0.015, self_clearance_m=0.008,
                stage='synth_view',
            )
            if val.valid:
                return q_sol

    # 模式 B：在安全锚点周围加较大幅度关节扰动（依然验证无碰）
    for _ in range(25):
        base_q = np.asarray(anchors[int(rng.integers(0, len(anchors)))], dtype=np.float64)
        q_try = base_q + rng.normal(0.0, 0.16, size=6)
        q_try = np.clip(q_try, planner.ik.limits[:, 0] + 0.05, planner.ik.limits[:, 1] - 0.05)
        val = static_validator.check_path(
            q_try, q_try, base_pose, {},
            external_clearance_m=0.015, self_clearance_m=0.008,
            stage='synth_view_jitter',
        )
        if val.valid:
            return q_try
    return np.asarray(anchors[0], dtype=np.float64)


def _sample_object_layout(
    scene,
    scene_mode: str,
    rng: np.random.Generator,
) -> tuple[dict[str, tuple], list[str], np.ndarray]:
    """随机采样 0..4 个激活物体、局部遮挡组合及非激活物体停放位置。"""
    all_names = [s.name for s in EXP03A_DEFAULT_OBJECTS]
    k_choices = np.array([0, 1, 2, 3, 4])
    k_probs = np.array([0.06, 0.24, 0.32, 0.24, 0.14])
    k = int(rng.choice(k_choices, p=k_probs))
    active = list(rng.choice(all_names, size=k, replace=False)) if k > 0 else []

    x_hi = 1.20 if scene_mode == 'shelf35' else 1.24
    placed_xy: list[tuple[float, float, float]] = []  # (x, y, radius_approx)
    obj_poses: dict[str, tuple] = {}

    def _obj_rad(nm: str) -> float:
        sp = scene.specs[nm]
        return 0.5 * math.hypot(sp.size[0], sp.size[1])

    # 45% 概率在多物体帧中主动构造近前方局部遮挡对
    ordered_active = list(active)
    if len(ordered_active) >= 2 and rng.random() < 0.48:
        back_name, front_name = ordered_active[0], ordered_active[1]
        bx = float(rng.uniform(1.03, x_hi))
        by = float(rng.uniform(-0.15, 0.15))
        r_b, r_f = _obj_rad(back_name), _obj_rad(front_name)
        fx = float(np.clip(bx - rng.uniform(r_b + r_f + 0.025, 0.14), 0.935, bx - r_b - r_f - 0.02))
        fy = float(np.clip(by + rng.uniform(-0.085, 0.085), -0.22, 0.22))
        for nm, x, y in ((back_name, bx, by), (front_name, fx, fy)):
            qw, qx, qy, qz = _yaw_quat_wxyz(float(rng.uniform(-180.0, 180.0)))
            obj_poses[nm] = (x, y, scene.resting_z(nm), qw, qx, qy, qz)
            placed_xy.append((x, y, _obj_rad(nm)))
        remaining = ordered_active[2:]
    else:
        remaining = ordered_active

    for nm in remaining:
        rn = _obj_rad(nm)
        for _ in range(40):
            x = float(rng.uniform(0.935, x_hi))
            y = float(rng.uniform(-0.24, 0.24))
            if all(math.hypot(x - px, y - py) >= (rn + pr + 0.022) for px, py, pr in placed_xy):
                qw, qx, qy, qz = _yaw_quat_wxyz(float(rng.uniform(-180.0, 180.0)))
                obj_poses[nm] = (x, y, scene.resting_z(nm), qw, qx, qy, qz)
                placed_xy.append((x, y, rn))
                break

    # 非激活物体默认停放至相机视锥远外，仅 15% 保留原 park_pos 以覆盖边缘可见情况
    keep_default_park = bool(rng.random() < 0.15)
    for idx, nm in enumerate(all_names):
        if nm not in obj_poses:
            if not keep_default_park:
                obj_poses[nm] = (2.45, -1.80 + 0.30 * idx, 0.15)

    if placed_xy:
        cx = float(np.mean([p[0] for p in placed_xy])) + float(rng.uniform(-0.05, 0.05))
        cy = float(np.mean([p[1] for p in placed_xy])) + float(rng.uniform(-0.06, 0.06))
        cz = float(rng.uniform(0.53, 0.62))
    else:
        cx = float(rng.uniform(0.98, 1.15))
        cy = float(rng.uniform(-0.14, 0.14))
        cz = float(rng.uniform(0.52, 0.60))
    return obj_poses, sorted(k_nm for k_nm in active if k_nm in obj_poses), np.array([cx, cy, cz], dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description='M2B-3 independent randomized synthetic RGB + semantic mask collector')
    parser.add_argument('--scene', choices=('tabletop', 'shelf35'), required=True)
    parser.add_argument('--num-frames', type=int, default=100)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument(
        '--out-dir', type=Path,
        default=ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b3_synth_dataset',
    )
    parser.add_argument('--render-gpu', type=int, default=None)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(
        device=SIMULATION_CFG.device,
        rendering_mode=SIMULATION_CFG.rendering_mode,
        headless=True,
        enable_cameras=True,
    )
    args = parser.parse_args()

    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=640, height=480, window_width=640, window_height=480, multi_gpu=False)
    app = launcher.app

    import torch
    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime

    out_dir = Path(args.out_dir)
    frames_dir = out_dir / 'frames'
    frames_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / 'manifest.json'

    scene_name = 'exp03a5_shelf35' if args.scene == 'shelf35' else 'exp03a_table50'
    cam_cfg = replace(
        get_wrist_camera_config(REAL_INTRINSICS, enable_camera_preview=False),
        extra_data_types=('instance_id_segmentation_fast',),
    )

    runtime = SimulationRuntime(
        RuntimeOptions(
            device=args.device,
            gripper_type='parallel',
            scene=scene_name,
            enable_camera=True,
            camera_cfg=cam_cfg,
            render=not args.headless,
            base_safety_mode='task',
            settle_steps=4,
            strict_demo_asserts=False,
        ),
        launch_request=launch_request,
    )

    try:
        rng = np.random.default_rng(int(args.seed))
        planner = GraspPlanner6D(table_height_m=0.50)
        static_validator = UsdCollisionValidator.from_observed_scene(
            build_static_fixture_shapes(runtime.scene.cfg), [],
        )

        # 预先索引所有需要做颜色随机化的 PreviewSurface shader 输入句柄
        stage = runtime.sim.stage
        obj_shaders = {
            spec.name: _collect_diffuse_shaders(stage, spec.prim_path)
            for spec in runtime.scene.cfg.objects
        }
        table_shaders = _collect_diffuse_shaders(stage, runtime.scene.cfg.table_path)
        shelf_shaders = _collect_diffuse_shaders(stage, '/World/Scene/ShelfTop')
        print(
            f'[M2B-3 COLLECT] scene={scene_name}, target_frames={args.num_frames}, seed={args.seed}, '
            f'shaders={{obj:{ {k: len(v) for k, v in obj_shaders.items()} }, table:{len(table_shaders)}, shelf:{len(shelf_shaders)}}}',
            flush=True,
        )

        runtime.reset(base_pose=(0.35, 0.0, 0.0))
        for _ in range(6):
            runtime.step(render=False)

        records: list[dict] = []
        t_start = time.perf_counter()
        class_pixel_totals = {name: 0 for name in SEMANTIC_CLASS_NAMES}

        for i in range(int(args.num_frames)):
            bx = float(rng.uniform(0.24, 0.48))
            by = float(rng.uniform(-0.14, 0.14))
            byaw = float(rng.uniform(-0.14, 0.14))
            base_pose = (bx, by, byaw)

            obj_poses, active_names, look_xyz = _sample_object_layout(runtime.scene, args.scene, rng)
            q_view = _sample_collision_free_view_q(args.scene, base_pose, look_xyz, planner, static_validator, rng)

            # 实时随机化每个物体颜色、桌板/货架颜色与全局光照
            color_meta = {}
            for nm, shaders in obj_shaders.items():
                col = _jitter_hsv_color(NOMINAL_OBJECT_COLORS[nm], rng)
                _set_shaders_color(shaders, col)
                color_meta[nm] = list(col)
            t_col = _jitter_hsv_color(NOMINAL_TABLE_COLOR, rng, dh=0.04, ds_range=(0.70, 1.30), dv_range=(0.65, 1.30))
            _set_shaders_color(table_shaders, t_col)
            if shelf_shaders:
                s_col = tuple(
                    round(float(np.clip(c + rng.uniform(-0.14, 0.14), 0.18, 0.86)), 4)
                    for c in NOMINAL_SHELF_COLOR
                )
                _set_shaders_color(shelf_shaders, s_col)
            light_meta = _randomize_distant_light(stage, rng)

            # 重置底盘与物体，并将机械臂直接定位至无碰观察构型
            runtime.reset(base_pose=base_pose, object_poses=obj_poses)
            q_t = runtime.robot.data.joint_pos[:, runtime.ids].clone()
            q_t[0] = q_t.new_tensor(q_view.tolist())
            runtime.robot.write_joint_state_to_sim(q_t, torch.zeros_like(q_t), joint_ids=runtime.ids)
            runtime.robot.set_joint_position_target(q_t, joint_ids=runtime.ids)
            runtime.arm_command.reset(tuple(float(v) for v in q_view))
            for _ in range(5):
                runtime.step(render=False)

            frame = runtime.capture_rgbd(max_render_steps=4)
            if frame is None or frame.rgb is None or frame.instance_id_mask is None:
                print(f'  [WARN] frame {i} capture failed, skipping', flush=True)
                continue

            rgb_u8 = np.asarray(frame.rgb, dtype=np.uint8)
            if rgb_u8.ndim == 3 and rgb_u8.shape[2] == 4:
                rgb_u8 = rgb_u8[:, :, :3]
            sem_mask = instance_id_to_semantic_label_map(frame.instance_id_mask, frame.instance_id_to_labels)

            sample_id = f'{args.scene}_{int(args.seed)}_{i:04d}'
            npz_rel = f'frames/{sample_id}.npz'
            np.savez_compressed(
                out_dir / npz_rel,
                rgb=rgb_u8,
                semantic_mask=sem_mask,
            )

            px_counts = {}
            for cid, cname in enumerate(SEMANTIC_CLASS_NAMES):
                cnt = int((sem_mask == cid).sum())
                px_counts[cname] = cnt
                class_pixel_totals[cname] += cnt

            rec = dict(
                sample_id=sample_id,
                file=npz_rel,
                scene=args.scene,
                seed=int(args.seed),
                active_objects=active_names,
                base_pose=[round(v, 4) for v in base_pose],
                pixel_counts=px_counts,
                rgb_mean=round(float(rgb_u8.mean()), 2),
                light=light_meta,
                colors=color_meta,
            )
            records.append(rec)
            if i < 3 or (i + 1) % 20 == 0 or (i + 1) == int(args.num_frames):
                fg_px = sum(v for k, v in px_counts.items() if k != 'background')
                print(
                    f'  [{i+1:3d}/{args.num_frames}] {sample_id} | active={active_names} | '
                    f'fg_px={fg_px:5d} | rgb_mean={rec["rgb_mean"]:5.1f} | light_I={light_meta.get("intensity")}',
                    flush=True,
                )

        # 合并写入 manifest.json（按 sample_id 去重，方便 tabletop 与 shelf35 顺序追加）
        existing = []
        if manifest_path.exists():
            prev = json.loads(manifest_path.read_text(encoding='utf-8'))
            existing = [r for r in prev.get('samples', []) if r.get('scene') != args.scene]
        merged = existing + records
        manifest = dict(
            class_names=list(SEMANTIC_CLASS_NAMES),
            total_samples=len(merged),
            by_scene={
                sc: sum(1 for r in merged if r.get('scene') == sc)
                for sc in sorted({r.get('scene', 'unknown') for r in merged})
            },
            samples=merged,
        )
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
        elapsed = time.perf_counter() - t_start
        print(
            f'[M2B-3 COLLECT DONE] scene={args.scene}, saved={len(records)} frames in {elapsed:.1f}s '
            f'({elapsed / max(1, len(records)):.2f}s/frame) | total_manifest={len(merged)} | '
            f'class_px={class_pixel_totals}',
            flush=True,
        )
    except Exception:
        traceback.print_exc()
        raise
    finally:
        runtime.close()
        app.close()


if __name__ == '__main__':
    main()
