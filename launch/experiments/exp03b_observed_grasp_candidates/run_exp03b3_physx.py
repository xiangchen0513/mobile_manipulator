"""M2B-3 小规模真实 PhysX 视觉闭环验证（4–6 组，含局部遮挡、颜色/光照扰动与目标未检出处理）。

科研约束与红线：
1. 在线阶段使用轻量 PyTorch SemanticSegmenter（仅输入实渲染 D435 RGB + 任务指定 target_class），
   严禁向在线感知、拟合或规划模块传入任何动态物体真实位姿、真实尺寸或仿真实例真值；
2. 几何家族先验仅由 target_class_to_shape_family(target_class) 映射，严禁读取 runtime.scene.specs；
3. 当 SemanticSegmenter 报告 target_found=False 时，系统必须安全中止（0 规划、0 动臂、executed=False、
   physical_grasp_success=None、physical_collision=None、failure_stage='L0_target_not_found'）；
4. 所有候选统一通过 build_candidate_evaluation_record(..., strict_feature_whitelist=True) 落盘，
   严格分离纯在线可观测特征（features）与离线/实验元数据（experiment_metadata），未执行候选物理标签严格为 None。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.m2b_offline_eval import (
    compute_estimation_errors,
    offline_gt_verify_candidate,
)
from mobile_manipulator.perception.observed_grasp_candidates import (
    extract_m2b1_instance_masks,
    generate_and_plan_observed_candidates,
)
from mobile_manipulator.perception.segmenter import (
    SemanticSegmenter,
    target_class_to_shape_family,
)
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    _move_arm_tracked,
    build_candidate_evaluation_record,
    build_scene_collision_shapes,
    build_static_fixture_shapes,
    execute_grasp_6dof,
)

TABLE_H = 0.50
SHELF_FRONT_X = 0.90

VIEWPOINT_Q_RAD: dict[str, tuple[float, ...]] = {
    'V_high_front':   (-0.129, -0.792, -0.970,  0.122,  0.913, -0.159),
    'V_side_oblique': (-0.878, -0.142, -1.495,  0.982,  1.577, -1.492),
    'S_front_high':   (-0.109, -0.597, -0.756,  0.548,  0.167, -1.607),
}


@dataclass(frozen=True)
class M2B3PhysXTrialSpec:
    trial_name: str
    scene_mode: str                         # 'tabletop' | 'shelf35'
    target_class: str                       # 任务指定抓取目标类别（在线唯一语义输入）
    active_objects: dict[str, tuple[float, float, float]]  # name -> (x, y, yaw_deg)
    base_pose: tuple[float, float, float]
    viewpoint_name: str
    retract_mode: str
    expect_target_present: bool = True
    color_overrides: dict[str, tuple[float, float, float]] | None = None
    light_override: dict | None = None      # {'intensity': float, 'rotate_xyz_deg': (rx, ry, rz)}


def build_m2b3_physx_trials(scene_mode: str) -> list[M2B3PhysXTrialSpec]:
    if scene_mode == 'shelf35':
        return [
            M2B3PhysXTrialSpec(
                trial_name='L5_shf35_bottle_extract',
                scene_mode='shelf35',
                target_class='bottle',
                active_objects={'bottle': (1.04, 0.02, 0.0)},
                base_pose=(0.32, 0.00, 0.0),
                viewpoint_name='S_front_high',
                retract_mode='shelf_extract',
            ),
            M2B3PhysXTrialSpec(
                trial_name='L6_shf35_occ_box_extract',
                scene_mode='shelf35',
                target_class='box',
                active_objects={'box': (1.05, -0.02, 12.0), 'can': (0.95, 0.095, 0.0)},
                base_pose=(0.32, 0.00, 0.0),
                viewpoint_name='S_front_high',
                retract_mode='shelf_extract',
            ),
        ]

    # 开放桌面 4 组：基础纸盒、颜色+光照偏移水瓶、前置罐头局部遮挡水瓶、缺席目标安全拒识测试
    return [
        M2B3PhysXTrialSpec(
            trial_name='L1_tbl_box_nominal',
            scene_mode='tabletop',
            target_class='box',
            active_objects={'box': (1.03, 0.04, 18.0)},
            base_pose=(0.35, 0.00, 0.0),
            viewpoint_name='V_high_front',
            retract_mode='vertical',
        ),
        M2B3PhysXTrialSpec(
            trial_name='L2_tbl_bottle_color_light_shift',
            scene_mode='tabletop',
            target_class='bottle',
            active_objects={'bottle': (1.04, -0.05, 0.0)},
            base_pose=(0.35, 0.00, 0.0),
            viewpoint_name='V_high_front',
            retract_mode='vertical',
            # 偏离默认蓝绿色的偏青/亮蓝外观 + 更暗/偏斜光照（检验非硬编码颜色鲁棒性）
            color_overrides={'bottle': (0.16, 0.42, 0.78)},
            light_override={'intensity': 2100.0, 'rotate_xyz_deg': (-38.0, 26.0, -15.0)},
        ),
        M2B3PhysXTrialSpec(
            trial_name='L3_tbl_occ_bottle_by_can',
            scene_mode='tabletop',
            target_class='bottle',
            active_objects={'bottle': (1.07, 0.00, 0.0), 'can': (0.95, 0.045, 0.0)},
            base_pose=(0.35, 0.00, 0.0),
            viewpoint_name='V_side_oblique',
            retract_mode='vertical',
        ),
        M2B3PhysXTrialSpec(
            trial_name='L4_tbl_target_not_found',
            scene_mode='tabletop',
            target_class='bottle',
            active_objects={'box': (1.03, -0.04, 10.0), 'can': (1.01, 0.09, 0.0)},
            base_pose=(0.35, 0.00, 0.0),
            viewpoint_name='V_high_front',
            retract_mode='vertical',
            expect_target_present=False,
        ),
    ]


def _yaw_quat_wxyz(yaw_deg: float) -> tuple[float, float, float, float]:
    half = 0.5 * math.radians(float(yaw_deg))
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _set_prim_diffuse_color(stage, root_path: str, rgb: tuple[float, float, float]):
    from pxr import Gf, Usd, UsdShade
    prim = stage.GetPrimAtPath(root_path)
    if not prim or not prim.IsValid():
        return
    vec = Gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2]))
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdShade.Shader):
            inp = UsdShade.Shader(p).GetInput('diffuseColor')
            if inp:
                inp.Set(vec)


def _set_distant_light(stage, intensity: float, rotate_xyz_deg: tuple[float, float, float]):
    from pxr import Gf, UsdGeom, UsdLux
    from scipy.spatial.transform import Rotation
    prim = stage.GetPrimAtPath('/World/Light')
    if not prim or not prim.IsValid():
        return
    light = UsdLux.DistantLight(prim)
    light.GetIntensityAttr().Set(float(intensity))
    light.GetColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
    xformable = UsdGeom.Xformable(prim)
    orient_op = None
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeOrient:
            orient_op = op
            break
    if orient_op is None:
        orient_op = xformable.AddOrientOp()
    qx, qy, qz, qw = Rotation.from_euler('xyz', [float(v) for v in rotate_xyz_deg], degrees=True).as_quat()
    if orient_op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble:
        orient_op.Set(Gf.Quatd(float(qw), Gf.Vec3d(float(qx), float(qy), float(qz))))
    else:
        orient_op.Set(Gf.Quatf(float(qw), Gf.Vec3f(float(qx), float(qy), float(qz))))


def _mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    p = np.asarray(pred, dtype=bool)
    g = np.asarray(gt, dtype=bool)
    u = int((p | g).sum())
    return float((p & g).sum()) / max(1, u) if u > 0 else 1.0


def main():
    parser = argparse.ArgumentParser(description='M2B-3 small-scale live PhysX closed-loop verification')
    parser.add_argument('--scene', choices=('tabletop', 'shelf35'), required=True)
    parser.add_argument(
        '--checkpoint', type=Path,
        default=ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b3_checkpoints/best_lite_unet.pt',
    )
    parser.add_argument(
        '--rm4d', type=Path,
        default=ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz',
    )
    parser.add_argument('--seg-device', type=str, default='cpu')
    parser.add_argument('--k-plan', type=int, default=16)
    parser.add_argument('--render-every', type=int, default=4)
    parser.add_argument('--out', type=Path, default=None)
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
    launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720, multi_gpu=False)
    app = launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out or (ROOT / 'generated/experiments/exp03b_observed_grasp_candidates' / f'{ts}_m2b3_physx_{args.scene}')
    out_dir.mkdir(parents=True, exist_ok=True)

    rm4d = ComfortRM4D.load(args.rm4d)
    planner = GraspPlanner6D(table_height_m=TABLE_H)
    segmenter = SemanticSegmenter(args.checkpoint, device=args.seg_device)

    scene_name = 'exp03a5_shelf35' if args.scene == 'shelf35' else 'exp03a_table50'
    # 仅用于离线事后统计分割 mIoU，严禁传入在线模块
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
            settle_steps=30,
            strict_demo_asserts=False,
        ),
        launch_request=launch_request,
    )

    try:
        render_flag = not args.headless
        render_every = max(1, int(args.render_every))
        runtime.reset(base_pose=(0.35, 0.0, 0.0))
        for _ in range(20):
            runtime.step(render=render_flag)

        static_fixture_shapes = build_static_fixture_shapes(runtime.scene.cfg)
        gt_validator = UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(runtime.scene.cfg))
        q_home_nom = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=float)
        stage = runtime.sim.stage

        trials = build_m2b3_physx_trials(args.scene)
        print(
            f'[M2B-3 PHYSX] Running {len(trials)} live visual closed-loop trials '
            f'(scene={scene_name}, seg={segmenter.arch}@{args.seg_device}, k_plan={args.k_plan})...',
            flush=True,
        )

        trial_rows: list[dict] = []
        candidate_records: list[dict] = []

        for idx, spec in enumerate(trials, 1):
            # 1) 恢复默认颜色与光照，再按用例施加可选颜色/光照扰动
            for sc_obj in runtime.scene.cfg.objects:
                _set_prim_diffuse_color(stage, sc_obj.prim_path, sc_obj.color)
            _set_distant_light(stage, 3000.0, (0.0, 0.0, 0.0))
            if spec.color_overrides:
                for nm, col in spec.color_overrides.items():
                    _set_prim_diffuse_color(stage, runtime.scene.specs[nm].prim_path, col)
            if spec.light_override:
                _set_distant_light(
                    stage,
                    spec.light_override['intensity'],
                    spec.light_override['rotate_xyz_deg'],
                )

            # 2) 摆放激活物体；非激活物体停放到相机视野外，避免干扰缺席类别测试
            obj_poses = {}
            for nm, (ox, oy, oyaw) in spec.active_objects.items():
                qw, qx, qy, qz = _yaw_quat_wxyz(oyaw)
                obj_poses[nm] = (ox, oy, runtime.scene.resting_z(nm), qw, qx, qy, qz)
            for p_i, sc_obj in enumerate(runtime.scene.cfg.objects):
                if sc_obj.name not in obj_poses:
                    obj_poses[sc_obj.name] = (2.45, -1.80 + 0.30 * p_i, 0.15)

            active_name_for_scene = spec.target_class if spec.target_class in spec.active_objects else next(iter(spec.active_objects))
            runtime.reset(base_pose=spec.base_pose, active_target=active_name_for_scene, object_poses=obj_poses)
            for s_i in range(35):
                if runtime.step(render=bool(render_flag and (s_i % render_every == 0 or s_i == 34))) is None:
                    raise RuntimeError('Simulation stopped during settle')

            # 离线真值快照（仅用于事后评测，严禁传入在线模块）
            gt_scene_poses = runtime.scene.collision_body_poses()
            gt_target_spec = runtime.scene.specs[spec.target_class] if spec.expect_target_present else None
            gt_target_pos, gt_target_quat = (
                runtime.scene.object_pose(spec.target_class) if spec.expect_target_present else (None, None)
            )

            # 3) 移动腕部 D435 相机至观察视角并采集真实 RGB-D
            q_view = np.asarray(VIEWPOINT_Q_RAD[spec.viewpoint_name], dtype=float)
            ok_v, v_reason, _ = _move_arm_tracked(
                runtime, q_view, speed=0.80, tol=0.025, timeout_s=10.0,
                render=render_flag, render_every=render_every, settle_steps=10,
            )
            if not ok_v:
                raise RuntimeError(f'Failed to reach viewpoint {spec.viewpoint_name}: {v_reason}')
            frame = runtime.capture_rgbd(max_render_steps=10)
            if frame is None or frame.rgb is None:
                raise RuntimeError(f'Failed to capture RGB-D on {spec.trial_name}')

            # 退回标准起始构型 q_home
            ok_h, h_reason, _ = _move_arm_tracked(
                runtime, q_home_nom, speed=0.85, tol=0.025, timeout_s=10.0,
                render=render_flag, render_every=render_every, settle_steps=12,
            )
            if not ok_h:
                raise RuntimeError(f'Failed to return to q_home: {h_reason}')
            q_start = np.asarray(runtime.actual_arm_q(), dtype=float)

            # 4) 纯在线语义分割（仅传入实渲染 RGB + 任务指定 target_class）
            rgb_u8 = np.asarray(frame.rgb, dtype=np.uint8)
            if rgb_u8.ndim == 3 and rgb_u8.shape[2] == 4:
                rgb_u8 = rgb_u8[:, :, :3]
            seg_res = segmenter.predict(rgb=rgb_u8, target_class=spec.target_class)

            # 离线计算分割 IoU（绝不进入在线特征）
            gt_t_mask, gt_o_mask = extract_m2b1_instance_masks(
                frame,
                f'/World/Scene/Obj_{spec.target_class}',
            )
            offline_target_iou = round(_mask_iou(seg_res.target_mask, gt_t_mask), 4)
            offline_obs_iou = round(_mask_iou(seg_res.obstacle_mask, gt_o_mask), 4) if gt_o_mask.any() else None

            # 5) 纯在线零真值候选生成与规划（shape_family 仅由 target_class 映射！）
            pipe_res = generate_and_plan_observed_candidates(
                frame,
                seg_res.target_mask,
                seg_res.obstacle_mask,
                base_pose=spec.base_pose,
                q_plan_start=q_start,
                rm4d=rm4d,
                planner=planner,
                static_fixture_shapes=static_fixture_shapes,
                table_height_m=TABLE_H,
                retract_mode=spec.retract_mode,
                shelf_front_edge_x=SHELF_FRONT_X,
                target_class=spec.target_class,
                target_found=seg_res.target_found,
                seg_target_confidence=seg_res.target_confidence,
                k_plan_budget=int(args.k_plan),
            )

            # 离线误差统计
            est_err = (
                compute_estimation_errors(pipe_res.estimate, gt_target_spec, gt_target_pos, gt_target_quat)
                if spec.expect_target_present and gt_target_spec is not None and gt_target_pos is not None and gt_target_quat is not None
                else dict(center_err_mm=None, width_err_mm=None, height_err_mm=None)
            )

            # 6) 纯在线执行门控：仅由 selected is not None 决定是否执行（严禁使用 spec.expect_target_present 阻断执行）；
            #    spec.expect_target_present 仅用于离线事后真值复核（offline_gt_verify_candidate）。
            selected = pipe_res.selected
            exec_report = None
            top1_gt_ok = False
            top1_gt_reason = 'no_feasible_plan'

            if selected is not None:
                if spec.expect_target_present and gt_target_spec is not None and gt_target_pos is not None and gt_target_quat is not None:
                    top1_gt_ok, top1_gt_reason = offline_gt_verify_candidate(
                        selected,
                        gt_validator=gt_validator,
                        planner=planner,
                        q_home=q_start,
                        base_pose=spec.base_pose,
                        gt_scene_poses=gt_scene_poses,
                        gt_target_spec=gt_target_spec,
                        gt_target_pos=gt_target_pos,
                        gt_target_quat=gt_target_quat,
                    )
                else:
                    top1_gt_ok, top1_gt_reason = False, 'absent_target_false_positive'
                online_validator = UsdCollisionValidator.from_observed_scene(
                    static_fixture_shapes, pipe_res.observed_obstacle_shapes,
                )
                exec_report = execute_grasp_6dof(
                    runtime,
                    planner,
                    online_validator,
                    selected.grasp,
                    trial_name=spec.trial_name,
                    object_name=spec.target_class,
                    angle_label=selected.grasp.label,
                    base_pose=spec.base_pose,
                    render=render_flag,
                    render_every=render_every,
                    online_planning_mode=True,
                    precomputed_plan=selected.plan,
                )

            # 7) 按白名单严格隔离在线特征与实验元数据，统一落盘候选数据集
            for cand in pipe_res.candidates:
                is_sel = (selected is not None and cand.candidate_id == selected.candidate_id and exec_report is not None)
                feat_obs = dict(cand.features)
                feat_obs['post_plan_rank'] = int(cand.rank)
                feat_obs['online_score'] = float(cand.online_score)
                cand_rec = build_candidate_evaluation_record(
                    candidate_id=f'{spec.trial_name}__{cand.candidate_id}',
                    features=feat_obs,
                    grasp=cand.grasp,
                    metadata=dict(
                        trial_name=spec.trial_name,
                        scene_name=scene_name,
                        target_class=spec.target_class,
                        shape_family_prior=target_class_to_shape_family(spec.target_class),
                        expect_target_present=spec.expect_target_present,
                        seg_backend=segmenter.backend_name,
                        seg_arch=segmenter.arch,
                        offline_target_mask_iou=offline_target_iou,
                        offline_obstacle_mask_iou=offline_obs_iou,
                    ),
                    strict_feature_whitelist=True,
                    report=exec_report if is_sel else None,
                    plan=cand.plan,
                    l1_ok=cand.l1_ok,
                    l1_reason=cand.l1_reason,
                )
                candidate_records.append(cand_rec)

            if not seg_res.target_found:
                executed = False
                phys_success = None
                phys_collision = None
                failure_stage = 'L0_target_not_found'
                reason = seg_res.segmentation_metadata.get('not_found_reason', 'target_not_found')
                expected_outcome_ok = not spec.expect_target_present
                extract_clr = None
                hold_clr = None
                dz_min = 0.0
            elif exec_report is not None:
                executed = bool(exec_report.executed)
                phys_success = exec_report.physical_grasp_success
                phys_collision = exec_report.physical_collision
                failure_stage = exec_report.failure_stage
                reason = exec_report.reason
                expected_outcome_ok = bool(exec_report.success) if spec.expect_target_present else False
                extract_clr = exec_report.extracted_end_clearance_m
                hold_clr = exec_report.hold_end_clearance_m
                dz_min = float(exec_report.hold_min_dz_m)
            else:
                executed = False
                phys_success = None
                phys_collision = None
                failure_stage = 'L1_fit_failed' if not pipe_res.estimate.valid else 'L2_L3_no_feasible_plan'
                reason = pipe_res.estimate.failure_reason if not pipe_res.estimate.valid else 'no_feasible_plan'
                expected_outcome_ok = not spec.expect_target_present
                extract_clr = None
                hold_clr = None
                dz_min = 0.0

            row = dict(
                trial_name=spec.trial_name,
                scene_name=scene_name,
                target_class=spec.target_class,
                shape_family_prior=target_class_to_shape_family(spec.target_class),
                expect_target_present=spec.expect_target_present,
                seg_target_found=bool(seg_res.target_found),
                seg_target_confidence=float(seg_res.target_confidence),
                seg_inference_ms=float(seg_res.segmentation_metadata['inference_ms']),
                offline_target_iou=offline_target_iou,
                offline_obstacle_iou=offline_obs_iou,
                est_valid=bool(pipe_res.estimate.valid),
                center_err_mm=est_err['center_err_mm'],
                width_err_mm=est_err['width_err_mm'],
                num_planned=int(pipe_res.num_planned),
                num_planning_feasible=int(pipe_res.num_planning_feasible),
                top1_offline_gt_ok=bool(top1_gt_ok) if spec.expect_target_present else None,
                top1_offline_gt_reason=top1_gt_reason if spec.expect_target_present else 'absent_target_case',
                executed=executed,
                physical_grasp_success=phys_success,
                physical_collision=phys_collision,
                expected_outcome_ok=bool(expected_outcome_ok),
                failure_stage=failure_stage,
                reason=reason,
                hold_min_dz_cm=round(dz_min * 100.0, 2),
                extracted_end_clearance_mm=round(extract_clr * 1000.0, 2) if extract_clr is not None else None,
                hold_end_clearance_mm=round(hold_clr * 1000.0, 2) if hold_clr is not None else None,
            )
            trial_rows.append(row)
            status = (
                'SAFE_REJECT(NOT_FOUND)' if (not spec.expect_target_present and not seg_res.target_found)
                else ('PHYS_PASS' if phys_success is True else f'FAIL@{failure_stage}')
            )
            print(
                f'  [{idx}/{len(trials)}] {spec.trial_name:32s} | found={int(seg_res.target_found)} '
                f'conf={seg_res.target_confidence:.3f} tIoU={offline_target_iou:.3f} | '
                f'cErr={row["center_err_mm"]}mm | {status:22s} | '
                f'dz={row["hold_min_dz_cm"]:5.1f}cm clr={row["hold_end_clearance_mm"]}mm | {reason}',
                flush=True,
            )

        with (out_dir / 'candidate_dataset.jsonl').open('w', encoding='utf-8') as f:
            for r in candidate_records:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')

        pos_rows = [r for r in trial_rows if r['expect_target_present']]
        neg_rows = [r for r in trial_rows if not r['expect_target_present']]
        exec_rows = [r for r in pos_rows if r['executed']]
        summary = dict(
            scene_name=scene_name,
            seg_arch=segmenter.arch,
            seg_device=args.seg_device,
            n_total=len(trial_rows),
            n_target_present=len(pos_rows),
            n_target_absent=len(neg_rows),
            present_phys_pass=int(sum(r['physical_grasp_success'] is True for r in pos_rows)),
            present_executed=len(exec_rows),
            present_physical_collisions=int(sum(r['physical_collision'] is True for r in exec_rows)),
            absent_correctly_rejected=int(sum((not r['seg_target_found']) and (not r['executed']) for r in neg_rows)),
            candidate_records_saved=len(candidate_records),
            unexecuted_null_labels_verified=all(
                (r['physical_grasp_success'] is None and r['physical_collision'] is None)
                for r in candidate_records if not r['executed']
            ),
            mean_seg_inference_ms=round(float(np.mean([r['seg_inference_ms'] for r in trial_rows])), 2),
        )
        (out_dir / 'summary.json').write_text(
            json.dumps(dict(summary=summary, trials=trial_rows), indent=2, ensure_ascii=False),
            encoding='utf-8',
        )
        print('\n[M2B-3 PHYSX SUMMARY]', json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        print(f'[M2B-3 PHYSX DONE] Outputs saved to {out_dir}', flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        runtime.close()
        app.close()


if __name__ == '__main__':
    main()
