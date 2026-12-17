"""任务三专项诊断：夹爪物理能力、USD/PhysX 参数一致性核查与控制变量滑脱根因实验。

严格遵守研究规范：
1. 严禁修改冻结夹爪文件（description/parallel_gripper.usda）与默认 YCB 资产文件；
2. 质量、摩擦与抬升速度改变仅在独立诊断脚本运行期通过 PhysX 运行时接口施加，明确标注为
   `diagnostic_intervention`，每次试验结束后立即恢复原始参数；
3. 同一物体在全部梯度中严格固定同一物体几何、初始位姿、抓取位姿与预先规划好的同一条关节轨迹，
   仅改变单一控制变量，逐阶段 120 Hz 采集：
   - 目标开度 vs 左右指实际位移、实际净空与左右对称偏差
   - 闭合后物体在 EEF 坐标系下的相对位姿
   - PhysX 可获取的关节驱动力/计算力矩与接触状态
   - close / micro_lift / extract / post_lift / hold_2s 各阶段相对滑移（3D 与竖向）
   - 滑移超阈值（>10 mm）与任务判据首次失败的时间戳与阶段。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.assets.ycb_registry import load_ycb_manifest
from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
from mobile_manipulator.config.gripper_cfg import get_gripper_cfg
from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    GraspPose6D,
    HOLD_SUCCESS_DURATION_S,
    LIFT_SUCCESS_MIN_DZ_M,
    UsdCollisionValidator,
    _apply_optional_base_hold,
    build_scene_collision_shapes,
    object_world_max_x,
)
from mobile_manipulator.tasks.mobile_baselines import reset_shelf_scenario
from mobile_manipulator.tasks.shelf_scenarios import ShelfScenarioSpec


def _audit_usd_and_physx(runtime, scene_name: str) -> dict:
    """核查 USD 原始属性、配置参数与 PhysX 运行时实际加载值是否完全一致。"""
    from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade

    stage = runtime.sim.stage
    cfg_g = get_gripper_cfg('parallel')
    robot = runtime.robot
    rview = robot.root_physx_view

    # 1) USD 夹爪关节与手指材质核查
    usd_joints = {}
    for jn in ('xarm_parallel_left_joint', 'xarm_parallel_right_joint'):
        p = stage.GetPrimAtPath(f'/World/Robot/joints/{jn}')
        info = {'exists': bool(p.IsValid())}
        if p.IsValid():
            for attr_name in (
                'drive:linear:physics:stiffness',
                'drive:linear:physics:damping',
                'drive:linear:physics:maxForce',
                'drive:linear:physics:type',
                'physics:lowerLimit',
                'physics:upperLimit',
                'physxJoint:maxJointVelocity',
                'physxMimicJoint:rotX:gearing',
                'physxMimicJoint:rotX:offset',
                'physxMimicJoint:rotX:naturalFrequency',
                'physxMimicJoint:rotX:dampingRatio',
            ):
                a = p.GetAttribute(attr_name)
                if a and a.IsValid() and a.HasAuthoredValueOpinion():
                    val = a.Get()
                    info[attr_name] = float(val) if isinstance(val, (int, float)) else str(val)
        usd_joints[jn] = info

    usd_fingers = {}
    for fn in ('xarm_left_finger', 'xarm_right_finger'):
        p = stage.GetPrimAtPath(f'/World/Robot/{fn}')
        col_p = stage.GetPrimAtPath(f'/World/Robot/{fn}/parallel_shape')
        finfo = {'prim_exists': bool(p.IsValid()), 'collider_exists': bool(col_p.IsValid())}
        if p.IsValid():
            m_attr = p.GetAttribute('physics:mass')
            finfo['usd_mass_kg'] = float(m_attr.Get()) if (m_attr and m_attr.IsValid()) else None
        if col_p.IsValid():
            apx = col_p.GetAttribute('physics:approximation')
            finfo['approximation'] = str(apx.Get()) if (apx and apx.IsValid()) else None
            rel = col_p.GetRelationship('material:binding:physics')
            rel2 = col_p.GetRelationship('material:binding')
            finfo['physics_mat_targets'] = [str(t) for t in rel.GetTargets()] if (rel and rel.IsValid()) else []
            finfo['generic_mat_targets'] = [str(t) for t in rel2.GetTargets()] if (rel2 and rel2.IsValid()) else []
        usd_fingers[fn] = finfo

    # Default physicsScene material
    def_mat_info = {}
    dmp = stage.GetPrimAtPath('/physicsScene/defaultMaterial')
    if dmp.IsValid():
        for an in ('physics:staticFriction', 'physics:dynamicFriction', 'physics:restitution', 'physxMaterial:frictionCombineMode'):
            a = dmp.GetAttribute(an)
            if a and a.IsValid():
                v = a.Get()
                def_mat_info[an] = float(v) if isinstance(v, (int, float)) else str(v)

    # 2) PhysX 运行时实际加载的夹爪 DOF 参数与手指材质
    j_ids, j_names = robot.find_joints(['xarm_parallel_left_joint', 'xarm_parallel_right_joint'], preserve_order=True)
    stiff = rview.get_dof_stiffnesses()[0].cpu().numpy()
    damp = rview.get_dof_dampings()[0].cpu().numpy()
    maxf = rview.get_dof_max_forces()[0].cpu().numpy()
    maxv = rview.get_dof_max_velocities()[0].cpu().numpy()
    lims = rview.get_dof_limits()[0].cpu().numpy()
    physx_joints = {}
    for jid, jn in zip(j_ids, j_names):
        physx_joints[jn] = dict(
            dof_index=int(jid),
            stiffness=round(float(stiff[jid]), 4),
            damping=round(float(damp[jid]), 4),
            max_force=round(float(maxf[jid]), 4),
            max_velocity=round(float(maxv[jid]), 4),
            lower_limit=round(float(lims[jid, 0]), 5),
            upper_limit=round(float(lims[jid, 1]), 5),
        )

    b_ids, b_names = robot.find_bodies(['xarm_left_finger', 'xarm_right_finger'], preserve_order=True)
    bmass = rview.get_masses()[0].cpu().numpy()
    bcom = rview.get_coms()[0].cpu().numpy()
    binert = rview.get_inertias()[0].cpu().numpy()
    physx_fingers = {}
    for bid, bn in zip(b_ids, b_names):
        physx_fingers[bn] = dict(
            body_index=int(bid),
            mass_kg=round(float(bmass[bid]), 6),
            com_xyz=[round(float(v), 5) for v in bcom[bid, :3]],
            inertia_diag=[round(float(binert[bid, 0]), 8), round(float(binert[bid, 4]), 8), round(float(binert[bid, 8]), 8)],
        )

    # Robot material properties per shape if available
    finger_physx_materials = {}
    try:
        rmat = rview.get_material_properties()[0].cpu().numpy()  # (num_shapes, 3): [static, dynamic, restitution]
        finger_physx_materials['num_robot_shapes'] = int(rmat.shape[0])
        finger_physx_materials['unique_materials_static_dyn_rest'] = sorted(
            {tuple(round(float(x), 3) for x in row) for row in rmat}
        )
    except Exception as exc:
        finger_physx_materials['error'] = str(exc)

    # 3) 场景中全部刚体物体（内置或全部 12 YCB）的 PhysX 运行时质量、质心、惯量、摩擦材质与碰撞体核查
    manifest = load_ycb_manifest().get('assets', {})
    scene_objects_audit = {}
    for nm, obj in runtime.scene.objects.items():
        ov = obj.root_physx_view
        m_val = float(ov.get_masses()[0].cpu().item())
        c_val = ov.get_coms()[0].cpu().numpy().reshape(-1)[:3]
        i_val = ov.get_inertias()[0].cpu().numpy().reshape(-1)
        mats = ov.get_material_properties()[0].cpu().numpy()
        # 统计 USD 下的碰撞体类型
        root_p = stage.GetPrimAtPath(obj.cfg.prim_path)
        col_shapes = []
        if root_p.IsValid():
            for pr in Usd.PrimRange(root_p):
                if pr.HasAPI(UsdPhysics.CollisionAPI):
                    en = pr.GetAttribute('physics:collisionEnabled')
                    if en and en.IsValid() and not bool(en.Get()):
                        continue
                    apx = pr.GetAttribute('physics:approximation')
                    col_shapes.append(f"{pr.GetTypeName()}:{apx.Get() if (apx and apx.IsValid()) else 'prim'}")
        sp = runtime.scene.specs[nm]
        yid = nm[4:] if nm.startswith('ycb_') else None
        man_mass = manifest.get(yid, {}).get('official_mass_kg') if yid else None
        scene_objects_audit[nm] = dict(
            spec_mass_kg=round(float(sp.mass), 5),
            manifest_mass_kg=man_mass,
            physx_loaded_mass_kg=round(m_val, 5),
            mass_match=bool(abs(m_val - float(sp.mass)) < 1e-3),
            physx_com_xyz=[round(float(v), 5) for v in c_val],
            physx_inertia_diag=[round(float(i_val[0]), 7), round(float(i_val[4]), 7), round(float(i_val[8]), 7)],
            physx_material_static_dyn_rest=[[round(float(x), 3) for x in row] for row in mats[:4]],
            num_physx_shapes=int(mats.shape[0]),
            usd_colliders=col_shapes,
        )

    return dict(
        scene=scene_name,
        config_parallel_gripper=dict(
            stiffness=cfg_g.stiffness,
            damping=cfg_g.damping,
            max_force=cfg_g.max_force,
            max_velocity=cfg_g.max_velocity,
            max_target_speed=cfg_g.max_target_speed,
            q_min=cfg_g.q_min,
            q_max=cfg_g.q_max,
            minimum_gap=cfg_g.minimum_gap,
            finger_mass=cfg_g.finger_mass,
        ),
        usd_joints=usd_joints,
        usd_fingers=usd_fingers,
        default_physics_material=def_mat_info,
        physx_joints=physx_joints,
        physx_fingers=physx_fingers,
        finger_physx_materials=finger_physx_materials,
        scene_objects_audit=scene_objects_audit,
    )


def _read_gripper_telemetry(runtime, planner, base_pose, target_obj, j_left_id: int, j_right_id: int, link6_bid: int):
    robot = runtime.robot
    jp = robot.data.joint_pos[0].detach().cpu().numpy()
    q_l = float(jp[j_left_id])
    q_r = float(jp[j_right_id])
    gap_mm = (0.002 + q_l + q_r) * 1000.0
    asym_mm = abs(q_l - q_r) * 1000.0

    # 读取关节驱动力 / 计算力矩（若 PhysX 接口可用）
    app_f_l = app_f_r = comp_f_l = comp_f_r = None
    try:
        at = robot.data.applied_torque[0].detach().cpu().numpy()
        app_f_l, app_f_r = float(at[j_left_id]), float(at[j_right_id])
    except Exception:
        pass
    try:
        ct = robot.data.computed_torque[0].detach().cpu().numpy()
        comp_f_l, comp_f_r = float(ct[j_left_id]), float(ct[j_right_id])
    except Exception:
        pass
    meas_f_l = meas_f_r = None
    try:
        jf = robot.root_physx_view.get_link_incoming_joint_force()[0].detach().cpu().numpy()
        # link_incoming_joint_force shape (num_bodies, 6): [fx, fy, fz, tx, ty, tz]
        l_bid, r_bid = runtime._t3_finger_bids
        # 夹指滑动轴为局部 Y，取法向夹持合力幅值（前 3 分量范数）及 Y 分量
        meas_f_l = float(np.linalg.norm(jf[l_bid, :3]))
        meas_f_r = float(np.linalg.norm(jf[r_bid, :3]))
    except Exception:
        try:
            mf = robot.root_physx_view.get_dof_projected_joint_forces()[0].detach().cpu().numpy()
            meas_f_l, meas_f_r = float(mf[j_left_id]), float(mf[j_right_id])
        except Exception:
            pass

    # link6 与目标物体世界位姿 -> 计算物体在 link6(夹爪基座) 坐标系下的相对位置
    b_st = robot.data.body_state_w[0, link6_bid].detach().cpu().numpy()
    T_w_l6 = pose_matrix(b_st[:3], b_st[3:7])
    t_st = target_obj.data.root_state_w[0].detach().cpu().numpy()
    p_obj_w = t_st[:3].astype(np.float64)
    p_obj_l6 = T_w_l6[:3, :3].T @ (p_obj_w - T_w_l6[:3, 3])

    # 接触状态
    n_finger_target_contacts = 0
    if runtime.collision_observer is not None:
        for pair, det in runtime.collision_observer.pair_details.items():
            joined = ' '.join(pair)
            if ('finger' in joined) and ('Obj_' in joined or 'Target' in joined):
                n_finger_target_contacts += int(det.get('points', 1))

    return dict(
        q_left_mm=q_l * 1000.0,
        q_right_mm=q_r * 1000.0,
        gap_mm=gap_mm,
        asym_mm=asym_mm,
        app_f_l=app_f_l,
        app_f_r=app_f_r,
        comp_f_l=comp_f_l,
        comp_f_r=comp_f_r,
        meas_f_l=meas_f_l,
        meas_f_r=meas_f_r,
        p_obj_w=p_obj_w,
        q_obj_wxyz=t_st[3:7].astype(np.float64),
        p_obj_l6=p_obj_l6,
        l6_z_w=float(b_st[2]),
        n_finger_target_contacts=n_finger_target_contacts,
    )


def _run_controlled_grasp_trial(
    runtime,
    spec: ShelfScenarioSpec,
    grasp: GraspPose6D,
    plan,
    *,
    planner: GraspPlanner6D,
    intervention_label: str,
    mass_kg: float | None = None,
    static_friction: float | None = None,
    dynamic_friction: float | None = None,
    lift_speed: float = 0.35,
    approach_speed: float = 0.35,
    transit_speed: float = 1.6,
) -> dict:
    """在固定物体、位姿、抓姿与轨迹下运行单次控制变量物理诊断试验（结束后自动还原质量/摩擦）。"""
    target_obj = runtime.scene.objects[spec.target_object]
    eval_spec = runtime.scene.specs[spec.target_object]
    ov = target_obj.root_physx_view
    env_ids = torch.tensor([0], dtype=torch.int32, device='cpu')

    orig_mass = ov.get_masses().clone()
    orig_inertia = ov.get_inertias().clone()
    orig_mat = ov.get_material_properties().clone()

    j_ids, _ = runtime.robot.find_joints(['xarm_parallel_left_joint', 'xarm_parallel_right_joint'], preserve_order=True)
    j_left_id, j_right_id = int(j_ids[0]), int(j_ids[1])
    l6_ids, _ = runtime.robot.find_bodies(['xarm_link6'], preserve_order=True)
    link6_bid = int(l6_ids[0])

    try:
        # 1) 场景复位
        reset_shelf_scenario(runtime, spec, render=False, settle_steps=35)

        # 2) 施加明确标注的诊断干预（质量/惯量等比缩放、或摩擦材质）
        if mass_kg is not None:
            m0 = float(orig_mass[0].item())
            scale = float(mass_kg) / max(m0, 1e-6)
            new_m = orig_mass.clone()
            new_m[0] = float(mass_kg)
            new_i = orig_inertia * scale
            ov.set_masses(new_m, env_ids)
            ov.set_inertias(new_i, env_ids)
        if static_friction is not None or dynamic_friction is not None:
            new_mat = orig_mat.clone()
            if static_friction is not None:
                new_mat[..., 0] = float(static_friction)
            if dynamic_friction is not None:
                new_mat[..., 1] = float(dynamic_friction)
            ov.set_material_properties(new_mat, env_ids)
        # 沉降 8 步使干预后属性稳定生效
        for _ in range(8):
            runtime.step(render=False)

        loaded_mass_g = round(float(ov.get_masses()[0].item()) * 1000.0, 2)
        loaded_mat = [round(float(x), 3) for x in ov.get_material_properties()[0, 0].cpu().numpy()]

        step0 = runtime.steps
        hold_pose = tuple(float(v) for v in spec.base_pose)
        hold_stats: dict = {}
        target_init = target_obj.data.root_state_w[0, :3].detach().cpu().numpy().copy()

        # 预开口 -> transit -> pregrasp -> grasp
        pre_cmd = float(grasp.pregrasp_gripper_command())
        runtime.submit_gripper_target(pre_cmd)
        for _ in range(150):
            _apply_optional_base_hold(runtime, hold_pose, hold_stats)
            runtime.step(render=False)
            if abs(runtime.actual_gripper_opening() - pre_cmd) < 0.03:
                break

        def _move_with_telemetry(q_tgt, speed: float, stage_name: str, settle_steps: int, ref_p_l6: np.ndarray | None, ref_t_z: float | None):
            runtime.submit_arm_target(list(q_tgt), speed=speed, tolerance_rad=0.03, timeout_s=8.0)
            st_log = {
                'stage': stage_name,
                'steps': 0,
                'max_rel_slip_3d_mm': 0.0,
                'max_rel_slip_z_mm': 0.0,
                'min_gap_mm': 999.0,
                'max_gap_mm': 0.0,
                'max_asym_mm': 0.0,
                'max_effort_l_N': None,
                'max_effort_r_N': None,
                'min_contacts': 999,
                'first_slip_gt10mm_sim_s': None,
                'end_dz_cm': None,
                'end_max_x_m': None,
                'collision': False,
            }
            done_settle = 0
            while st_log['steps'] < 1200:
                _apply_optional_base_hold(runtime, hold_pose, hold_stats)
                runtime.step(render=False)
                st_log['steps'] += 1
                if runtime.contact_safety.state != 'NORMAL':
                    st_log['collision'] = True
                    return False, 'contact_safety_stop', st_log
                tel = _read_gripper_telemetry(runtime, planner, spec.base_pose, target_obj, j_left_id, j_right_id, link6_bid)
                st_log['min_gap_mm'] = min(st_log['min_gap_mm'], tel['gap_mm'])
                st_log['max_gap_mm'] = max(st_log['max_gap_mm'], tel['gap_mm'])
                st_log['max_asym_mm'] = max(st_log['max_asym_mm'], tel['asym_mm'])
                st_log['min_contacts'] = min(st_log['min_contacts'], tel['n_finger_target_contacts'])
                eff_l = tel['meas_f_l'] if tel['meas_f_l'] is not None else tel['app_f_l']
                eff_r = tel['meas_f_r'] if tel['meas_f_r'] is not None else tel['app_f_r']
                if eff_l is not None:
                    st_log['max_effort_l_N'] = max(abs(eff_l), st_log['max_effort_l_N'] or 0.0)
                if eff_r is not None:
                    st_log['max_effort_r_N'] = max(abs(eff_r), st_log['max_effort_r_N'] or 0.0)
                if ref_p_l6 is not None:
                    slip3d = float(np.linalg.norm(tel['p_obj_l6'] - ref_p_l6) * 1000.0)
                    # 世界竖向相对滑移：物体上升量 - EEF 上升量（负值表示物体向下滑脱）
                    slip_z = float((tel['l6_z_w'] - ref_t_z) - (tel['p_obj_w'][2] - target_init[2])) * 1000.0
                    st_log['max_rel_slip_3d_mm'] = max(st_log['max_rel_slip_3d_mm'], slip3d)
                    st_log['max_rel_slip_z_mm'] = max(st_log['max_rel_slip_z_mm'], slip_z)
                    if slip3d > 10.0 and st_log['first_slip_gt10mm_sim_s'] is None:
                        st_log['first_slip_gt10mm_sim_s'] = round((runtime.steps - step0) * runtime.dt, 3)

                q_err = float(np.max(np.abs(np.asarray(runtime.actual_arm_q()) - np.asarray(q_tgt))))
                if q_err <= 0.03 and runtime.arm_command.state == 'HOLD':
                    done_settle += 1
                    if done_settle >= settle_steps:
                        st_log['end_dz_cm'] = round(float(tel['p_obj_w'][2] - target_init[2]) * 100.0, 2)
                        st_log['end_max_x_m'] = round(float(object_world_max_x(eval_spec, tel['p_obj_w'], tel['q_obj_wxyz'])), 4)
                        return True, 'ok', st_log
            return False, 'timeout', st_log

        for nm_s, q_s, sp_s in (
            ('transit', plan.q_transit, transit_speed),
            ('pregrasp', plan.q_pregrasp, transit_speed),
            ('approach', plan.q_grasp, approach_speed),
        ):
            ok_m, rsn_m, _ = _move_with_telemetry(q_s, sp_s, nm_s, 6, None, None)
            if not ok_m:
                return dict(
                    intervention_label=intervention_label,
                    loaded_mass_g=loaded_mass_g,
                    loaded_mat=loaded_mat,
                    lift_speed=lift_speed,
                    success=False,
                    failure_stage=nm_s,
                    reason=rsn_m,
                )

        # 3) 闭合夹爪 1.5 s（180 步）
        runtime.submit_gripper_target(0.0)
        close_eff_l = close_eff_r = None
        close_contacts = 0
        for _ in range(180):
            _apply_optional_base_hold(runtime, hold_pose, hold_stats)
            runtime.step(render=False)
            tel_c = _read_gripper_telemetry(runtime, planner, spec.base_pose, target_obj, j_left_id, j_right_id, link6_bid)
            el = tel_c['meas_f_l'] if tel_c['meas_f_l'] is not None else tel_c['app_f_l']
            er = tel_c['meas_f_r'] if tel_c['meas_f_r'] is not None else tel_c['app_f_r']
            if el is not None:
                close_eff_l = max(abs(el), close_eff_l or 0.0)
            if er is not None:
                close_eff_r = max(abs(er), close_eff_r or 0.0)
            close_contacts = max(close_contacts, tel_c['n_finger_target_contacts'])

        tel_after_close = _read_gripper_telemetry(runtime, planner, spec.base_pose, target_obj, j_left_id, j_right_id, link6_bid)
        ref_p_l6 = tel_after_close['p_obj_l6'].copy()
        ref_l6_z = float(tel_after_close['l6_z_w'])
        close_drift_xy_mm = round(float(np.linalg.norm(tel_after_close['p_obj_w'][:2] - target_init[:2]) * 1000.0), 2)
        opening_after_close = round(float(runtime.actual_gripper_opening()), 4)

        stage_logs = []
        first_slip_stage = None
        first_slip_t = None

        def _reg(sl):
            nonlocal first_slip_stage, first_slip_t
            sl_clean = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in sl.items()}
            stage_logs.append(sl_clean)
            if first_slip_stage is None and sl['first_slip_gt10mm_sim_s'] is not None:
                first_slip_stage = sl['stage']
                first_slip_t = sl['first_slip_gt10mm_sim_s']

        # 4) 微抬 -> 水平抽出 -> 货架外抬升 -> 2 s 悬停
        ok_ml, rsn_ml, sl_ml = _move_with_telemetry(plan.q_micro_lift, lift_speed, 'micro_lift', 6, ref_p_l6, ref_l6_z)
        _reg(sl_ml)

        n_wp = len(plan.q_extract_waypoints)
        ext_ok_all = ok_ml
        for wp_i, q_wp in enumerate(plan.q_extract_waypoints):
            if not ext_ok_all:
                break
            ok_e, _, sl_e = _move_with_telemetry(q_wp, lift_speed, f'extract_wp{wp_i}', 18 if wp_i == n_wp - 1 else 4, ref_p_l6, ref_l6_z)
            _reg(sl_e)
            if not ok_e:
                ext_ok_all = False

        tel_ext = _read_gripper_telemetry(runtime, planner, spec.base_pose, target_obj, j_left_id, j_right_id, link6_bid)
        ext_max_x = float(object_world_max_x(eval_spec, tel_ext['p_obj_w'], tel_ext['q_obj_wxyz']))
        ext_clr_mm = round((float(grasp.shelf_front_edge_x) - ext_max_x) * 1000.0, 2)

        if ext_ok_all and plan.q_lift is not None:
            ok_pl, _, sl_pl = _move_with_telemetry(plan.q_lift, lift_speed, 'post_lift', 6, ref_p_l6, ref_l6_z)
            _reg(sl_pl)

        tel_lift = _read_gripper_telemetry(runtime, planner, spec.base_pose, target_obj, j_left_id, j_right_id, link6_bid)
        lift_dz_cm = round(float(tel_lift['p_obj_w'][2] - target_init[2]) * 100.0, 2)

        # 2 s 悬停（无论前面是否已滑脱均运行完成记录完整滑移曲线，再按严格 L5/L6/L7 判成败）
        hold_steps = int(round(HOLD_SUCCESS_DURATION_S / runtime.dt))
        hold_min_dz = float(tel_lift['p_obj_w'][2] - target_init[2])
        hold_max_slip3d = 0.0
        hold_max_slipz = 0.0
        hold_eff_l = hold_eff_r = None
        hold_first_slip_t = None
        for _ in range(hold_steps):
            _apply_optional_base_hold(runtime, hold_pose, hold_stats)
            runtime.step(render=False)
            tel_h = _read_gripper_telemetry(runtime, planner, spec.base_pose, target_obj, j_left_id, j_right_id, link6_bid)
            dz_h = float(tel_h['p_obj_w'][2] - target_init[2])
            hold_min_dz = min(hold_min_dz, dz_h)
            s3 = float(np.linalg.norm(tel_h['p_obj_l6'] - ref_p_l6) * 1000.0)
            sz = float((tel_h['l6_z_w'] - ref_l6_z) - dz_h) * 1000.0
            hold_max_slip3d = max(hold_max_slip3d, s3)
            hold_max_slipz = max(hold_max_slipz, sz)
            if s3 > 10.0 and hold_first_slip_t is None:
                hold_first_slip_t = round((runtime.steps - step0) * runtime.dt, 3)
            el = tel_h['meas_f_l'] if tel_h['meas_f_l'] is not None else tel_h['app_f_l']
            er = tel_h['meas_f_r'] if tel_h['meas_f_r'] is not None else tel_h['app_f_r']
            if el is not None:
                hold_eff_l = max(abs(el), hold_eff_l or 0.0)
            if er is not None:
                hold_eff_r = max(abs(er), hold_eff_r or 0.0)
        if first_slip_stage is None and hold_first_slip_t is not None:
            first_slip_stage = 'hold_2s'
            first_slip_t = hold_first_slip_t

        tel_end = _read_gripper_telemetry(runtime, planner, spec.base_pose, target_obj, j_left_id, j_right_id, link6_bid)
        hold_max_x = float(object_world_max_x(eval_spec, tel_end['p_obj_w'], tel_end['q_obj_wxyz']))
        hold_clr_mm = round((float(grasp.shelf_front_edge_x) - hold_max_x) * 1000.0, 2)
        hold_min_dz_cm = round(hold_min_dz * 100.0, 2)
        hold_final_dz_cm = round(float(tel_end['p_obj_w'][2] - target_init[2]) * 100.0, 2)

        # 按与正式执行器完全一致的 L5/L6/L7 判据确定成败与首败阶段
        if opening_after_close < 0.06:
            success, fail_stage, reason = False, 'L5_contact_established', f'closed_empty({opening_after_close})'
        elif ext_clr_mm <= 0.0:
            success, fail_stage, reason = False, 'L6_lift_achieved', f'not_extracted(clr={ext_clr_mm:+.1f}mm)'
        elif lift_dz_cm < LIFT_SUCCESS_MIN_DZ_M * 100.0:
            success, fail_stage, reason = False, 'L6_lift_achieved', f'insufficient_lift(dz={lift_dz_cm:.1f}cm)'
        elif hold_min_dz_cm < LIFT_SUCCESS_MIN_DZ_M * 100.0:
            success, fail_stage, reason = False, 'L7_hold_stable_2s', f'slipped_in_hold(min_dz={hold_min_dz_cm:.1f}cm)'
        elif hold_clr_mm <= 0.0:
            success, fail_stage, reason = False, 'L7_hold_stable_2s', f'reentered_shelf(clr={hold_clr_mm:+.1f}mm)'
        else:
            success, fail_stage, reason = True, 'PASS', 'full_physics_shelf_extract_2s_hold_success'

        # 汇总各关键阶段最大滑移
        ml_slip = stage_logs[0]['max_rel_slip_3d_mm'] if stage_logs else None
        ext_slips = [s['max_rel_slip_3d_mm'] for s in stage_logs if s['stage'].startswith('extract_')]
        pl_slips = [s['max_rel_slip_3d_mm'] for s in stage_logs if s['stage'] == 'post_lift']

        return dict(
            diagnostic_intervention=True,
            intervention_label=intervention_label,
            target_object=spec.target_object,
            loaded_mass_g=loaded_mass_g,
            loaded_mat_static_dyn_rest=loaded_mat,
            lift_speed_rad_s=lift_speed,
            success=success,
            failure_stage=fail_stage,
            reason=reason,
            first_slip_gt10mm_stage=first_slip_stage,
            first_slip_gt10mm_sim_s=first_slip_t,
            close_target_opening=0.0,
            close_actual_opening=opening_after_close,
            close_q_left_mm=round(tel_after_close['q_left_mm'], 2),
            close_q_right_mm=round(tel_after_close['q_right_mm'], 2),
            close_gap_mm=round(tel_after_close['gap_mm'], 2),
            close_asym_mm=round(tel_after_close['asym_mm'], 2),
            close_drift_xy_mm=close_drift_xy_mm,
            close_rel_pos_l6_mm=[round(float(v) * 1000.0, 2) for v in ref_p_l6],
            close_max_effort_l_N=round(close_eff_l, 3) if close_eff_l is not None else None,
            close_max_effort_r_N=round(close_eff_r, 3) if close_eff_r is not None else None,
            close_max_contacts=close_contacts,
            micro_lift_max_slip3d_mm=ml_slip,
            extract_max_slip3d_mm=round(max(ext_slips), 2) if ext_slips else None,
            post_lift_max_slip3d_mm=round(max(pl_slips), 2) if pl_slips else None,
            hold_max_slip3d_mm=round(hold_max_slip3d, 2),
            hold_max_slipz_mm=round(hold_max_slipz, 2),
            hold_max_effort_l_N=round(hold_eff_l, 3) if hold_eff_l is not None else None,
            hold_max_effort_r_N=round(hold_eff_r, 3) if hold_eff_r is not None else None,
            ext_end_clearance_mm=ext_clr_mm,
            lift_dz_cm=lift_dz_cm,
            hold_min_dz_cm=hold_min_dz_cm,
            hold_final_dz_cm=hold_final_dz_cm,
            hold_end_clearance_mm=hold_clr_mm,
            stages=stage_logs,
        )
    finally:
        # 严格还原物体原始物理属性
        ov.set_masses(orig_mass, env_ids)
        ov.set_inertias(orig_inertia, env_ids)
        ov.set_material_properties(orig_mat, env_ids)


def main() -> int:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description='Task 3: Gripper USD/PhysX audit & controlled slip diagnosis.')
    parser.add_argument('--scene', choices=('exp04_rack35', 'exp04_rack35_ycb'), required=True)
    parser.add_argument('--target', type=str, required=True, help='can | ycb_005_tomato_soup_can')
    parser.add_argument('--out-json', type=str, required=True)
    parser.add_argument('--render-gpu', type=int, default=1)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720, multi_gpu=False)
    app = launcher.app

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
            enable_camera=False,
            camera_cfg=cam_cfg,
            render=False,
            base_safety_mode='task',
            settle_steps=35,
            strict_demo_asserts=False,
        ),
        launch_request=launch_request,
    )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # 1) 完整 USD & PhysX 参数审计
        audit = _audit_usd_and_physx(runtime, args.scene)
        print(f"[T3-AUDIT] scene={args.scene} physx_joints={audit['physx_joints']}", flush=True)
        print(f"[T3-AUDIT] usd_fingers={audit['usd_fingers']} default_mat={audit['default_physics_material']}", flush=True)

        # 2) 固定场景、固定抓取位姿、预先规划同一条无碰轨迹
        t_spec = runtime.scene.specs[args.target]
        sc = ShelfScenarioSpec(
            scenario_id=f'T3_DIAG_{args.scene}_{args.target}',
            category='gripper_capability_diag',
            scene_name=args.scene,
            target_object=args.target,
            target_class=t_spec.resolved_semantic_class,
            active_objects={args.target: (1.05, 0.00, 0.0)},
            base_pose=(0.28, 0.00, 0.0),
            view_sequence=('SV_front_mid',),
            description=f'Controlled gripper capability diagnosis on {args.target}',
        )
        reset_shelf_scenario(runtime, sc, render=False, settle_steps=35)

        planner = GraspPlanner6D(table_height_m=runtime.scene.cfg.shelf_floor_height)
        gt_val = UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(runtime.scene.cfg))
        q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)
        gt_poses = runtime.scene.collision_body_poses()
        t_pos, t_quat = runtime.scene.object_pose(args.target)
        T_gt = pose_matrix(t_pos, t_quat)

        # 依次尝试固定标准斜抓（75° -> 65° -> 60° -> 55°，az=0°，物体中上部 z = floor + 0.58*H），锁定后全程复用同一轨迹
        fbids, _ = runtime.robot.find_bodies(['xarm_left_finger', 'xarm_right_finger'], preserve_order=True)
        runtime._t3_finger_bids = (int(fbids[0]), int(fbids[1]))
        gz = float(runtime.scene.cfg.shelf_floor_height + 0.58 * float(t_spec.size[2]))
        diam = float(t_spec.size[0])
        chosen_pitch = None
        grasp = None
        plan = None
        for p_try in (75.0, 65.0, 60.0, 55.0):
            pitch_rad = math.radians(p_try)
            app_dir = (math.sin(pitch_rad), 0.0, -math.cos(pitch_rad))
            g_try = GraspPose6D(
                grasp_center_w=(1.05, 0.00, gz),
                approach_dir_w=app_dir,
                closing_axis_w=(0.0, 1.0, 0.0),
                grasp_width_m=diam,
                pregrasp_opening_m=0.088,
                tcp_offset_z_m=0.142,
                retract_mode='shelf_extract',
                micro_lift_m=0.04,
                shelf_front_edge_x=runtime.scene.cfg.shelf_front_edge_x,
                extract_clear_x_m=float(runtime.scene.cfg.shelf_front_edge_x - 0.5 * diam - 0.05),
                post_extract_lift_m=0.12,
            )
            pl_try = planner.plan(
                q_home, g_try, sc.base_pose,
                validator=gt_val, scene_body_poses=gt_poses,
                target_prim_prefix=t_spec.prim_path,
                target_object_spec=t_spec, target_world_pose=T_gt,
                early_exit=True,
            )
            if pl_try.valid:
                chosen_pitch = p_try
                grasp = g_try
                plan = pl_try
                break
        if plan is None or not plan.valid:
            raise RuntimeError('Fixed diagnostic trajectory failed to plan across 75/65/60/55 deg')
        print(
            f"[T3-PLAN] Fixed grasp planned OK: target={args.target} pitch={chosen_pitch}° diam={diam*1000:.1f}mm "
            f"gz={gz:.3f}m margin={plan.min_joint_margin_deg:.1f}° flipped={plan.flipped_180}",
            flush=True,
        )

        trials = []
        # A) 质量控制变量梯度（100, 200, 300, 350, 400, 500 g）
        for m_g in (100, 200, 300, 350, 400, 500):
            r = _run_controlled_grasp_trial(
                runtime, sc, grasp, plan, planner=planner,
                intervention_label=f'mass_{m_g}g_default_fric_speed035',
                mass_kg=m_g / 1000.0,
                lift_speed=0.35,
            )
            trials.append(r)
            print(
                f"  [MASS {m_g:3d}g] {'PASS' if r['success'] else 'FAIL':4s} ({r['failure_stage']}:{r['reason'][:28]}) | "
                f"gap={r['close_gap_mm']}mm asym={r['close_asym_mm']}mm fL={r['close_max_effort_l_N']}N | "
                f"slip(ml/ext/pl/h)={r['micro_lift_max_slip3d_mm']}/{r['extract_max_slip3d_mm']}/{r['post_lift_max_slip3d_mm']}/{r['hold_max_slip3d_mm']}mm "
                f"first10mm={r['first_slip_gt10mm_stage']}@{r['first_slip_gt10mm_sim_s']}s | dz={r['hold_min_dz_cm']}cm extClr={r['ext_end_clearance_mm']}mm",
                flush=True,
            )

        # B) 摩擦控制变量（固定 350 g 与 400 g，改变物体静/动摩擦）
        for m_g in (350, 400):
            for sf, df in ((0.50, 0.45), (0.80, 0.75), (1.20, 1.10)):
                r = _run_controlled_grasp_trial(
                    runtime, sc, grasp, plan, planner=planner,
                    intervention_label=f'fric_{sf:.2f}_at_{m_g}g',
                    mass_kg=m_g / 1000.0,
                    static_friction=sf,
                    dynamic_friction=df,
                    lift_speed=0.35,
                )
                trials.append(r)
                print(
                    f"  [FRIC {sf:.2f}@{m_g}g] {'PASS' if r['success'] else 'FAIL':4s} ({r['failure_stage']}:{r['reason'][:28]}) | "
                    f"slip(ml/ext/pl/h)={r['micro_lift_max_slip3d_mm']}/{r['extract_max_slip3d_mm']}/{r['post_lift_max_slip3d_mm']}/{r['hold_max_slip3d_mm']}mm "
                    f"first10mm={r['first_slip_gt10mm_stage']}@{r['first_slip_gt10mm_sim_s']}s | dz={r['hold_min_dz_cm']}cm",
                    flush=True,
                )

        # C) 抬升/抽出速度控制变量（固定 300 g 与 350 g，改变 lift_speed）
        for m_g in (300, 350):
            for lspd in (0.15, 0.35, 0.60):
                r = _run_controlled_grasp_trial(
                    runtime, sc, grasp, plan, planner=planner,
                    intervention_label=f'speed_{lspd:.2f}_at_{m_g}g',
                    mass_kg=m_g / 1000.0,
                    lift_speed=lspd,
                )
                trials.append(r)
                print(
                    f"  [SPD {lspd:.2f}@{m_g}g] {'PASS' if r['success'] else 'FAIL':4s} ({r['failure_stage']}:{r['reason'][:28]}) | "
                    f"slip(ml/ext/pl/h)={r['micro_lift_max_slip3d_mm']}/{r['extract_max_slip3d_mm']}/{r['post_lift_max_slip3d_mm']}/{r['hold_max_slip3d_mm']}mm "
                    f"first10mm={r['first_slip_gt10mm_stage']}@{r['first_slip_gt10mm_sim_s']}s | dz={r['hold_min_dz_cm']}cm",
                    flush=True,
                )

        payload = dict(
            timestamp=datetime.now().isoformat(timespec='seconds'),
            scene=args.scene,
            target=args.target,
            device=args.device,
            fixed_grasp=dict(
                center=list(grasp.grasp_center_w),
                pitch_deg=chosen_pitch,
                azimuth_deg=0.0,
                grasp_width_m=diam,
                pregrasp_opening_m=0.088,
                extract_clear_x_m=grasp.extract_clear_x_m,
                min_joint_margin_deg=round(float(plan.min_joint_margin_deg or 0.0), 2),
                flipped_180=bool(plan.flipped_180),
            ),
            audit=audit,
            trials=trials,
        )
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'[T3] Saved {len(trials)} trials + audit -> {out_path}', flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        return 1
    finally:
        runtime.close()
        app.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
