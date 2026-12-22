"""任务 2A.1–2A.2：xArm6 + 冻结平行夹爪 + D435 支架的 cuRobo 模型对齐、FK/IK/TCP 误差核验与球体保真度审计。

运行方式（使用项目内 third_party/curobo，绝不依赖外部源码目录）：
    PYTHONPATH="$PWD/third_party/curobo:$PWD" \
    "$HOME/miniconda3/envs/env_curobo/bin/python" -B \
    launch/experiments/exp05_curobo/verify_xarm6_model_alignment.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.control.arm_kinematics import UrdfArmChain
from mobile_manipulator.planning.curobo_xarm6_model import (
    Q_READY_COMFORT_RAD,
    assert_project_local_curobo,
    build_curobo_robot_config_dict,
    compute_parallel_finger_spheres_in_link6,
    get_joint_limits_rad,
)
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.tasks.grasp_executor_6dof import (
    DEFAULT_TCP_OFFSET_Z_M,
    FastConstrainedIK,
    UsdCollisionValidator,
    _rotmat_to_rotvec,
)
from mobile_manipulator.tasks.graspability import FINGER_TARGET_CENTER_OFFSET_M


def _wxyz_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q_wxyz]
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _rotmat_to_wxyz(R: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(R).as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


def _se2_matrix(base_pose: tuple[float, float, float]) -> np.ndarray:
    bx, by, byaw = base_pose
    c, s = math.cos(float(byaw)), math.sin(float(byaw))
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[0, 1], T[0, 3] = c, -s, float(bx)
    T[1, 0], T[1, 1], T[1, 3] = s, c, float(by)
    return T


def main() -> int:
    curobo_path, curobo_ver = assert_project_local_curobo()
    print(f'[OK] cuRobo local import verified: {curobo_path} (version={curobo_ver})')
    print(f'[OK] CUDA device: {torch.cuda.get_device_name(0)}')

    from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
    from curobo.kinematics import Kinematics, KinematicsCfg
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
    from curobo.types import GoalToolPose, JointState

    robot_dict, urdf_path, fidelity_audit = build_curobo_robot_config_dict(
        limit_mode='comfort',
        tool_frames=['xarm_link6', 'xarm_tcp_142', 'xarm_tcp_155'],
        collision_sphere_buffer=0.002,
    )
    print(f'[OK] Clean URDF generated: {urdf_path}')
    print('[INFO] Sphere fidelity summary:', json.dumps(fidelity_audit['_summary'], indent=2))
    for k in ('xarm_link1', 'xarm_link2', 'xarm_link3', 'xarm_link4', 'xarm_link5', 'xarm_link6', 'xarm_left_finger', 'xarm_right_finger'):
        f = fidelity_audit[k]
        print(
            f"  {k:18s}: n={f['n_spheres']:2d} r={f['sphere_radius_mm']:5.2f}mm "
            f"obb={f['obb_size_mm']} face_overrun={f['max_face_overrun_mm']:.3f}mm "
            f"med_undercut={f['surface_median_undercut_mm']:.2f}mm p95={f['surface_p95_undercut_mm']:.2f}mm"
        )

    # 1) Kinematics FK & joint limits verification
    kin_cfg = KinematicsCfg.from_data_dict(robot_dict)
    kin = Kinematics(kin_cfg)
    assert list(kin.joint_names) == list(ARM_CONTROL_CFG.joint_names), (
        f'Joint order mismatch: {kin.joint_names} vs {ARM_CONTROL_CFG.joint_names}'
    )

    curobo_lo = kin_cfg.get_joint_limits().position[0].detach().cpu().numpy()
    curobo_hi = kin_cfg.get_joint_limits().position[1].detach().cpu().numpy()
    ref_lims = get_joint_limits_rad('comfort')
    max_lim_err_rad = float(max(np.max(np.abs(curobo_lo - ref_lims[:, 0])), np.max(np.abs(curobo_hi - ref_lims[:, 1]))))
    print(f'[OK] Joint order matches exact xArm6 order; max joint-limit diff = {max_lim_err_rad:.2e} rad')

    # 准备测试构型：固定特征构型 + 200 个舒适限位随机构型
    rng = np.random.default_rng(20261218)
    named_configs = {
        'q_home': np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64),
        'q_ready_comfort': Q_READY_COMFORT_RAD.copy(),
        'SV_front_mid': np.deg2rad([2.1, -25.5, -35.1, 6.0, -20.7, -5.3]),
        'SV_left_oblique': np.deg2rad([54.4, -11.2, -77.2, -65.7, 90.6, 77.3]),
        'zeros_comfort_clipped': np.clip(np.zeros(6), ref_lims[:, 0] + 0.05, ref_lims[:, 1] - 0.05),
        'shelf_side_grasp_like': np.deg2rad([0.0, 15.0, -90.0, 0.0, -15.0, 0.0]),
        'top_down_grasp_like': np.deg2rad([10.0, 10.0, -100.0, 0.0, 90.0, 10.0]),
    }
    rand_qs = rng.uniform(ref_lims[:, 0] + 0.02, ref_lims[:, 1] - 0.02, size=(200, 6))
    all_qs = np.vstack([*named_configs.values(), rand_qs])

    # 批量计算 cuRobo FK (in base_footprint frame)
    q_t = torch.as_tensor(all_qs, device='cuda', dtype=torch.float32)
    js = JointState.from_position(q_t, joint_names=list(kin.joint_names))
    fk_state = kin.compute_kinematics(js)

    # 用三套项目参考 FK 核对：UrdfArmChain、FastConstrainedIK.tcp_world_pose、UsdCollisionValidator._robot_body_poses
    ref_chain = UrdfArmChain(KINEMATICS_URDF, root_link='xarm_link_base', end_link='xarm_xarm_gripper_base_link')
    p_base_arm, r_base_arm = ref_chain.fixed_transform('base_footprint', 'xarm_link_base')
    R_base_arm = r_base_arm.as_matrix()
    ref_ik = FastConstrainedIK(KINEMATICS_URDF)
    ref_val = UsdCollisionValidator.from_offline_cache([])

    test_bases = [(0.0, 0.0, 0.0), (0.28, 0.0, 0.0), (0.35, -0.18, 0.37)]
    fk_errors = {
        'xarm_link6_vs_UrdfArmChain': {'pos_mm': [], 'rot_deg': []},
        'xarm_link6_vs_UsdValidator': {'pos_mm': [], 'rot_deg': []},
        'xarm_tcp_142_vs_FastIK': {'pos_mm': [], 'rot_deg': []},
        'xarm_tcp_155_vs_FastIK': {'pos_mm': [], 'rot_deg': []},
    }
    named_report = {}

    for frame_name in ('xarm_link6', 'xarm_tcp_142', 'xarm_tcp_155'):
        p_curobo_all = fk_state.tool_poses.get_link_pose(frame_name).position.detach().cpu().numpy()
        q_curobo_all = fk_state.tool_poses.get_link_pose(frame_name).quaternion.detach().cpu().numpy()

        for i, q in enumerate(all_qs):
            p_cu_b = p_curobo_all[i].astype(np.float64)
            R_cu_b = _wxyz_to_rotmat(q_curobo_all[i])
            if frame_name == 'xarm_link6':
                p_arm, r_arm, _ = ref_chain.fk_jacobian(q)
                p_ref_b = p_base_arm + R_base_arm @ p_arm
                R_ref_b = R_base_arm @ r_arm.as_matrix()
                pe = float(np.linalg.norm(p_cu_b - p_ref_b) * 1000.0)
                re = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(R_ref_b @ R_cu_b.T))))
                fk_errors['xarm_link6_vs_UrdfArmChain']['pos_mm'].append(pe)
                fk_errors['xarm_link6_vs_UrdfArmChain']['rot_deg'].append(re)

                T_v = ref_val._robot_body_poses((0.0, 0.0, 0.0), q)['xarm_link6']
                pe_v = float(np.linalg.norm(p_cu_b - T_v[:3, 3]) * 1000.0)
                re_v = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(T_v[:3, :3] @ R_cu_b.T))))
                fk_errors['xarm_link6_vs_UsdValidator']['pos_mm'].append(pe_v)
                fk_errors['xarm_link6_vs_UsdValidator']['rot_deg'].append(re_v)
            else:
                tcp_z = DEFAULT_TCP_OFFSET_Z_M if frame_name == 'xarm_tcp_142' else FINGER_TARGET_CENTER_OFFSET_M
                key = f'{frame_name}_vs_FastIK'
                # 同时检验移动底盘变换一致性
                bp = test_bases[i % len(test_bases)]
                T_wb = _se2_matrix(bp)
                p_cu_w = T_wb[:3, :3] @ p_cu_b + T_wb[:3, 3]
                R_cu_w = T_wb[:3, :3] @ R_cu_b
                p_ref_w, R_ref_w = ref_ik.tcp_world_pose(bp, q, tcp_z)
                pe = float(np.linalg.norm(p_cu_w - p_ref_w) * 1000.0)
                re = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(R_ref_w @ R_cu_w.T))))
                fk_errors[key]['pos_mm'].append(pe)
                fk_errors[key]['rot_deg'].append(re)
                if i < len(named_configs):
                    cname = list(named_configs.keys())[i]
                    named_report.setdefault(cname, {})[frame_name] = dict(
                        base_pose=list(bp),
                        pos_err_mm=round(pe, 6),
                        rot_err_deg=round(re, 6),
                        p_ref_w=[round(float(x), 5) for x in p_ref_w],
                        p_curobo_w=[round(float(x), 5) for x in p_cu_w],
                    )

    print('\n=== FK & TCP Consistency Summary (7 named + 200 random configs, multi-base) ===')
    fk_summary = {}
    for k, d in fk_errors.items():
        pm = float(np.max(d['pos_mm']))
        rm = float(np.max(d['rot_deg']))
        fk_summary[k] = dict(
            n=len(d['pos_mm']),
            max_pos_err_mm=round(pm, 6),
            mean_pos_err_mm=round(float(np.mean(d['pos_mm'])), 6),
            max_rot_err_deg=round(rm, 6),
            mean_rot_err_deg=round(float(np.mean(d['rot_deg'])), 6),
        )
        print(f'  {k:32s}: max_pos={pm:.6f} mm | max_rot={rm:.6f} deg')
        assert pm < 0.05, f'FK position mismatch too large: {pm} mm'
        assert rm < 0.01, f'FK rotation mismatch too large: {rm} deg'

    # 2) IK Consistency & Comfort Limit Enforcement Check (on 30 random reachable comfort poses)
    print('\n=== cuRobo IK Consistency & Comfort Limit Check (30 reachable poses) ===')
    robot_dict_single, _, _ = build_curobo_robot_config_dict(
        limit_mode='comfort',
        tool_frames=['xarm_link6'],
        collision_sphere_buffer=0.002,
    )
    ik_cfg = InverseKinematicsCfg.create(
        robot=robot_dict_single,
        num_seeds=32,
        position_tolerance=0.0025,
        orientation_tolerance=math.radians(1.2),
        self_collision_check=True,
        use_cuda_graph=True,
    )
    ik_solver = InverseKinematics(ik_cfg)
    t_ik_check = 0
    ik_ok_count = 0
    ik_max_pos_err_mm = 0.0
    ik_max_rot_err_deg = 0.0
    ik_max_limit_violation_rad = 0.0
    ik_unique_branches_list = []

    test_qs_ik = rand_qs[:30]
    q_t30 = torch.as_tensor(test_qs_ik, device='cuda', dtype=torch.float32)
    fk30 = kin.compute_kinematics(JointState.from_position(q_t30, joint_names=list(kin.joint_names)))
    p30 = fk30.tool_poses.get_link_pose('xarm_link6').position.detach().cpu().numpy()
    quat30 = fk30.tool_poses.get_link_pose('xarm_link6').quaternion.detach().cpu().numpy()

    for i in range(len(test_qs_ik)):
        # 检查该随机构型在项目自碰撞下无碰再测 IK（避免要求 IK 求解本身自碰的构型）
        self_v = ref_val.check_path(test_qs_ik[i], test_qs_ik[i], (0.0, 0.0, 0.0), {}, stage='self_check')
        if not self_v.valid:
            continue
        t_ik_check += 1
        goal = GoalToolPose(
            tool_frames=['xarm_link6'],
            position=torch.tensor([[[[[float(p30[i, 0]), float(p30[i, 1]), float(p30[i, 2])]]]]], device='cuda', dtype=torch.float32),
            quaternion=torch.tensor([[[[[float(quat30[i, 0]), float(quat30[i, 1]), float(quat30[i, 2]), float(quat30[i, 3])]]]]], device='cuda', dtype=torch.float32),
        )
        res = ik_solver.solve_pose(goal, return_seeds=16)
        succ_mask = res.success.view(-1).detach().cpu().numpy().astype(bool)
        if succ_mask.any():
            ik_ok_count += 1
            sols = res.solution.view(-1, 6).detach().cpu().numpy()[succ_mask]
            # 统计不同构型分支数（L_inf > 0.15 rad 视为不同分支）
            uniq = []
            for s in sols:
                if all(np.max(np.abs(s - u)) > 0.15 for u in uniq):
                    uniq.append(s)
            ik_unique_branches_list.append(len(uniq))
            # 核查全部解均严格落在 XARM6_COMFORT_LIMITS_DEG 内且用项目 FastConstrainedIK.tcp_world_pose 复算误差
            for s in sols:
                viol = max(0.0, float(np.max(ref_lims[:, 0] - s)), float(np.max(s - ref_lims[:, 1])))
                ik_max_limit_violation_rad = max(ik_max_limit_violation_rad, viol)
                p_ref_w, R_ref_w = ref_ik.tcp_world_pose((0.0, 0.0, 0.0), s, 0.0)
                pe = float(np.linalg.norm(p_ref_w - p30[i]) * 1000.0)
                re = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(_wxyz_to_rotmat(quat30[i]) @ R_ref_w.T))))
                ik_max_pos_err_mm = max(ik_max_pos_err_mm, pe)
                ik_max_rot_err_deg = max(ik_max_rot_err_deg, re)

    print(
        f'  IK solved {ik_ok_count}/{t_ik_check} collision-free comfort targets | '
        f'max_pos_err={ik_max_pos_err_mm:.3f} mm | max_rot_err={ik_max_rot_err_deg:.3f} deg | '
        f'max_comfort_limit_viol={ik_max_limit_violation_rad:.2e} rad | '
        f'unique_branches_avg={np.mean(ik_unique_branches_list) if ik_unique_branches_list else 0:.2f}'
    )
    ik_solver.destroy()

    # 3) Verify MotionPlanner shared link_spheres buffer across IK / TrajOpt / GraphPlanner
    print('\n=== MotionPlanner Dynamic Finger & Attached-Object Sphere Sharing Verification ===')
    mp_cfg = MotionPlannerCfg.create(
        robot=robot_dict_single,
        collision_cache={'cuboid': 64},
        self_collision_check=True,
        position_tolerance=0.0025,
        orientation_tolerance=math.radians(1.2),
        use_cuda_graph=True,
    )
    mp = MotionPlanner(mp_cfg)
    ptr_traj = mp.trajopt_solver.kinematics.config.kinematics_config.link_spheres.data_ptr()
    ptr_ik = mp.ik_solver.kinematics.config.kinematics_config.link_spheres.data_ptr()
    ptr_graph = mp.graph_planner.kinematics.config.kinematics_config.link_spheres.data_ptr() if mp.graph_planner is not None else None
    print(f'  link_spheres data_ptr: trajopt={ptr_traj} ik={ptr_ik} graph={ptr_graph}')
    print(f'  same_ik_traj={ptr_traj == ptr_ik} same_graph_traj={ptr_traj == ptr_graph}')

    # 动态更新平行双指球体到 40 mm 宽度并确认三子模块同步看到新坐标
    lf40, rf40 = compute_parallel_finger_spheres_in_link6(0.040)
    kcfg = mp.kinematics.config.kinematics_config
    kcfg.update_link_spheres('xarm_left_finger', torch.as_tensor(lf40, device='cuda', dtype=torch.float32))
    kcfg.update_link_spheres('xarm_right_finger', torch.as_tensor(rf40, device='cuda', dtype=torch.float32))
    if ptr_ik != ptr_traj:
        mp.ik_solver.kinematics.config.kinematics_config.update_link_spheres('xarm_left_finger', torch.as_tensor(lf40, device='cuda', dtype=torch.float32))
        mp.ik_solver.kinematics.config.kinematics_config.update_link_spheres('xarm_right_finger', torch.as_tensor(rf40, device='cuda', dtype=torch.float32))
    if mp.graph_planner is not None and ptr_graph != ptr_traj:
        mp.graph_planner.kinematics.config.kinematics_config.update_link_spheres('xarm_left_finger', torch.as_tensor(lf40, device='cuda', dtype=torch.float32))
        mp.graph_planner.kinematics.config.kinematics_config.update_link_spheres('xarm_right_finger', torch.as_tensor(rf40, device='cuda', dtype=torch.float32))
    ik_lf_y = float(mp.ik_solver.kinematics.config.kinematics_config.get_link_spheres('xarm_left_finger')[:, 1].mean().item())
    tr_lf_y = float(mp.trajopt_solver.kinematics.config.kinematics_config.get_link_spheres('xarm_left_finger')[:, 1].mean().item())
    print(f'  After 40mm finger update: mean left_finger y_off (traj={tr_lf_y*1000:.2f}mm, ik={ik_lf_y*1000:.2f}mm, expected={(0.01696467+0.019)*1000:.2f}mm)')
    mp.destroy()

    out_dir = ROOT / 'generated' / 'experiments' / 'exp05_curobo'
    out_dir.mkdir(parents=True, exist_ok=True)
    report = dict(
        curobo_import_path=str(curobo_path),
        curobo_version=curobo_ver,
        gpu_name=torch.cuda.get_device_name(0),
        urdf_path=str(urdf_path),
        joint_names=list(kin.joint_names),
        max_joint_limit_diff_rad=max_lim_err_rad,
        sphere_fidelity_audit=fidelity_audit,
        fk_consistency=fk_summary,
        named_configs_fk=named_report,
        ik_consistency=dict(
            tested_collision_free=t_ik_check,
            solved=ik_ok_count,
            max_pos_err_mm=round(ik_max_pos_err_mm, 4),
            max_rot_err_deg=round(ik_max_rot_err_deg, 4),
            max_comfort_limit_violation_rad=ik_max_limit_violation_rad,
            avg_unique_branches=round(float(np.mean(ik_unique_branches_list)), 2) if ik_unique_branches_list else 0.0,
        ),
        shared_link_spheres=dict(
            same_ik_traj=(ptr_traj == ptr_ik),
            same_graph_traj=(ptr_traj == ptr_graph),
        ),
    )
    out_path = out_dir / 'xarm6_model_alignment_verification.json'
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'\n[DONE] Verification saved -> {out_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
