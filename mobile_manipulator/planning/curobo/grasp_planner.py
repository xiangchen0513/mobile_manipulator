"""基于项目内 cuRobo v2 的 xArm6 6-DoF 抓取与货架持物抽出规划器（独立、可切换接入，保留现有自研规划器作基线）。

安全与真实性设计：
1. 严格使用项目内部 `third_party/curobo/` 源码，默认锁死在 `XARM6_COMFORT_LIMITS_DEG` 舒适保护限位；
2. 绝不在末段接近或持物退出时盲目关闭夹指/掌部对邻物和静态结构的碰撞检查——仅在接近/抽出时
   关闭在线目标代理自身，始终保留全部静态货架/桌体与全部在线观测障碍物激活；
3. 按阶段动态更新平行双指球体（接近用 `pregrasp_opening_m`，持物抽出用 `grasp_width_m`）
   及 `attached_object` 持物扫掠球体（`HeldObjectSpec`）；
4. 每一条 cuRobo 输出轨迹均经过项目原 `UsdCollisionValidator`（15 轴 OBB SAT + 闭合扫掠 +
   全轨迹逐点舒适限位与腕部绕转统计）独立复核，缺失检查一律标为未验证、不得算安全成功。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.contracts.grasp_types import (
    GraspPose6D,
    HeldObjectSpec,
    TrajectoryPlan,
    ValidationResult,
)
from mobile_manipulator.contracts.gripper_geometry import PARALLEL_FINGER_MAX_GAP_M
from mobile_manipulator.contracts.math_utils import (
    _rotmat_to_rotvec,
    _rotmat_to_wxyz,
    _se2_world_to_base,
)
from mobile_manipulator.planning.curobo.xarm6_model import (
    ATTACHED_OBJECT_MAX_SPHERES,
    Q_READY_COMFORT_RAD,
    assert_project_local_curobo,
    build_curobo_robot_config_dict,
    compute_held_object_spheres_in_link6,
    compute_parallel_finger_spheres_in_link6,
    get_joint_limits_rad,
)
from mobile_manipulator.scene.collision_geometry import world_box
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    make_held_object_spec,
)


# _se2_world_to_base 与 _rotmat_to_wxyz 统一来自 contracts.math_utils。


def _extract_interpolated_np(result) -> np.ndarray:
    """从 cuRobo TrajOptSolverResult 提取 (T, 6) 稠密关节轨迹（自动截取有效步长）。"""
    interp = result.get_interpolated_plan()
    pos = interp.position
    while pos.ndim > 2:
        pos = pos[0]
    arr = pos.detach().cpu().numpy().astype(np.float64)
    # 剔除末尾完全重复的填充点（保留最后一个到达点）
    if len(arr) >= 2:
        last_idx = len(arr) - 1
        while last_idx > 1 and float(np.max(np.abs(arr[last_idx] - arr[last_idx - 1]))) < 1e-6:
            last_idx -= 1
        arr = arr[: last_idx + 1]
    return arr


def _downsample_waypoints(traj: np.ndarray, max_step_rad: float = 0.08) -> list[np.ndarray]:
    """按最大关节角变化稀疏采样关键航点（保留首尾与转折点，供 PhysX 或分段 OBB 校验使用）。"""
    if len(traj) == 0:
        return []
    if len(traj) == 1:
        return [traj[0].copy()]
    out = [traj[0].copy()]
    for i in range(1, len(traj) - 1):
        if float(np.max(np.abs(traj[i] - out[-1]))) >= max_step_rad:
            out.append(traj[i].copy())
    if float(np.max(np.abs(traj[-1] - out[-1]))) > 1e-6:
        out.append(traj[-1].copy())
    return out


def compute_trajectory_comfort_metrics(
    segments: dict[str, np.ndarray],
    comfort_limits_rad: np.ndarray,
    *,
    exclude_unfold_from_comfort_check: bool = True,
) -> dict[str, Any]:
    """统计全轨迹的关节裕度、舒适限位违背、总关节行程与腕部绕转指标。"""
    all_pts = []
    op_pts = []
    total_travel_rad = 0.0
    wrist_travel_rad = 0.0
    max_step_jump_rad = 0.0
    for seg_name, traj in segments.items():
        if traj is None or len(traj) == 0:
            continue
        arr = np.asarray(traj, dtype=np.float64).reshape(-1, 6)
        all_pts.append(arr)
        if not (exclude_unfold_from_comfort_check and seg_name == 'unfold_from_home'):
            op_pts.append(arr)
        if len(arr) >= 2:
            diffs = np.diff(arr, axis=0)
            total_travel_rad += float(np.sum(np.linalg.norm(diffs, axis=1)))
            wrist_travel_rad += float(np.sum(np.sum(np.abs(diffs[:, 3:6]), axis=1)))
            max_step_jump_rad = max(max_step_jump_rad, float(np.max(np.abs(diffs))))

    if not all_pts:
        return dict(
            valid=False,
            total_waypoints=0,
            total_travel_rad=0.0,
            wrist_travel_rad=0.0,
            max_step_jump_rad=0.0,
            op_min_comfort_margin_deg=-999.0,
            op_max_comfort_violation_deg=999.0,
            op_all_within_comfort=False,
            max_abs_q4_deg=0.0,
            max_abs_q6_deg=0.0,
        )

    full = np.vstack(all_pts)
    op = np.vstack(op_pts) if op_pts else full
    lo = comfort_limits_rad[:, 0][None, :]
    hi = comfort_limits_rad[:, 1][None, :]
    margins = np.minimum(op - lo, hi - op)
    min_margin_deg = float(np.rad2deg(np.min(margins)))
    max_viol_deg = float(np.rad2deg(max(0.0, -float(np.min(margins)))))
    return dict(
        valid=True,
        total_waypoints=int(len(full)),
        total_travel_rad=round(total_travel_rad, 4),
        wrist_travel_rad=round(wrist_travel_rad, 4),
        max_step_jump_rad=round(max_step_jump_rad, 4),
        op_min_comfort_margin_deg=round(min_margin_deg, 2),
        op_max_comfort_violation_deg=round(max_viol_deg, 3),
        op_all_within_comfort=bool(max_viol_deg <= 0.15),
        max_abs_q4_deg=round(float(np.rad2deg(np.max(np.abs(op[:, 3])))), 2),
        max_abs_q6_deg=round(float(np.rad2deg(np.max(np.abs(op[:, 5])))), 2),
    )


@dataclass
class CuRoboGraspPlanResult:
    """cuRobo 多阶段抓取规划结果（严格区分 cuRobo 自身结果与独立 UsdCollisionValidator 复核结果）。"""
    curobo_success: bool
    independent_audit_valid: bool
    valid: bool
    reason: str
    failure_stage: str
    flipped_180: bool
    used_home_unfold: bool
    tcp_pos_err_m: float
    tcp_rot_err_deg: float
    min_joint_margin_deg: float
    # 分段稠密轨迹（每段为 (T, 6) float64）
    segments: dict[str, np.ndarray] = field(default_factory=dict)
    # 独立 15 轴 OBB SAT 复核详情
    unfold_validation: ValidationResult | None = None
    pregrasp_validation: ValidationResult | None = None
    approach_validation: ValidationResult | None = None
    closing_validation: ValidationResult | None = None
    extract_validation: ValidationResult | None = None
    held_object_checked: bool = False
    held_object_proxy_source: str = 'none_unchecked'
    comfort_metrics: dict[str, Any] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    curobo_stage_status: dict[str, str] = field(default_factory=dict)

    def to_trajectory_plan_compatible(self) -> TrajectoryPlan:
        """导出与现有 `TrajectoryPlan` 结构兼容的摘要对象（供统一统计；完整多航点见 `segments`）。"""
        q_tr = None
        if 'unfold_from_home' in self.segments and len(self.segments['unfold_from_home']) > 0:
            q_tr = tuple(float(v) for v in self.segments['unfold_from_home'][-1])
        elif 'free_to_pregrasp' in self.segments and len(self.segments['free_to_pregrasp']) > 0:
            mid = len(self.segments['free_to_pregrasp']) // 2
            q_tr = tuple(float(v) for v in self.segments['free_to_pregrasp'][mid])
        q_pre = (
            tuple(float(v) for v in self.segments['free_to_pregrasp'][-1])
            if ('free_to_pregrasp' in self.segments and len(self.segments['free_to_pregrasp']) > 0)
            else None
        )
        q_g = (
            tuple(float(v) for v in self.segments['approach_linear'][-1])
            if ('approach_linear' in self.segments and len(self.segments['approach_linear']) > 0)
            else None
        )
        q_micro = (
            tuple(float(v) for v in self.segments['micro_lift'][-1])
            if ('micro_lift' in self.segments and len(self.segments['micro_lift']) > 0)
            else None
        )
        ext_wps: tuple[tuple[float, ...], ...] = ()
        if 'shelf_extract' in self.segments and len(self.segments['shelf_extract']) > 0:
            ds = _downsample_waypoints(self.segments['shelf_extract'], max_step_rad=0.06)
            ext_wps = tuple(tuple(float(v) for v in p) for p in ds[1:]) if len(ds) > 1 else (tuple(float(v) for v in ds[-1]),)
        q_lift = (
            tuple(float(v) for v in self.segments['post_lift'][-1])
            if ('post_lift' in self.segments and len(self.segments['post_lift']) > 0)
            else (ext_wps[-1] if ext_wps else q_micro)
        )
        return TrajectoryPlan(
            valid=self.valid,
            reason=self.reason,
            q_transit=q_tr,
            q_pregrasp=q_pre,
            q_grasp=q_g,
            q_lift=q_lift,
            flipped_180=self.flipped_180,
            tcp_pos_err_m=self.tcp_pos_err_m,
            tcp_rot_err_deg=self.tcp_rot_err_deg,
            min_joint_margin_deg=self.min_joint_margin_deg,
            sigma_min_6d=0.0,
            pregrasp_validation=self.pregrasp_validation,
            approach_validation=self.approach_validation,
            retract_mode='shelf_extract' if ('shelf_extract' in self.segments or q_micro is not None) else 'vertical',
            q_micro_lift=q_micro,
            q_extract_waypoints=ext_wps,
            extract_validation=self.extract_validation,
            closing_validation=self.closing_validation,
            held_object_checked=self.held_object_checked,
            held_object_proxy_source=self.held_object_proxy_source,
        )


def _canonicalize_quat_wxyz(q_wxyz: np.ndarray | Sequence[float]) -> tuple[float, float, float, float]:
    """规范化四元数符号（保证 q 与 -q 签名一致，同时完整保留三维旋转变化）。"""
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm > 1e-12:
        q = q / norm
    else:
        q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for c in q:
        if abs(float(c)) > 1e-9:
            if float(c) < 0.0:
                q = -q
            break
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def compute_cuboid_scene_signature(
    base_pose: tuple[float, float, float],
    cuboid_entries: Sequence[tuple[str, Sequence[float], Sequence[float]]],
    *,
    include_rotation: bool = True,
) -> str:
    """计算 cuRobo 场景缓存签名（默认完整纳入平移、尺寸与规范化四元数旋转）。

    `include_rotation=False` 仅保留用于单元测试复现 exp13/exp14 遗留旋转遗漏缺陷对照。
    """
    sig_parts = [f'{float(base_pose[0]):.5f},{float(base_pose[1]):.5f},{float(base_pose[2]):.5f}']
    for cname, dims, pose7 in cuboid_entries:
        d = [float(v) for v in dims[:3]]
        p = [float(v) for v in pose7[:7]]
        if include_rotation:
            qw, qx, qy, qz = _canonicalize_quat_wxyz(p[3:7])
            sig_parts.append(
                f'{cname}:{d[0]:.4f},{d[1]:.4f},{d[2]:.4f},'
                f'{p[0]:.4f},{p[1]:.4f},{p[2]:.4f},'
                f'{qw:.5f},{qx:.5f},{qy:.5f},{qz:.5f}'
            )
        else:
            sig_parts.append(
                f'{cname}:{d[0]:.4f},{d[1]:.4f},{d[2]:.4f},'
                f'{p[0]:.4f},{p[1]:.4f},{p[2]:.4f}'
            )
    return '|'.join(sig_parts)


class CuRoboGraspPlanner:
    """面向本课题 xArm6 + 冻结平行夹爪 + D435 支架的 cuRobo v2 运动规划封装。"""

    def __init__(
        self,
        *,
        limit_mode: str = 'comfort',
        max_cuboids: int = 80,
        collision_sphere_buffer: float = 0.002,
        optimizer_collision_activation_distance: float = 0.008,
        position_tolerance: float = 0.003,
        orientation_tolerance: float = math.radians(1.5),
        num_ik_seeds: int = 32,
        num_trajopt_seeds: int = 4,
        interpolation_dt: float = 0.025,
        use_cuda_graph: bool = True,
        warmup_iterations: int = 3,
    ):
        self.curobo_path, self.curobo_version = assert_project_local_curobo()
        self.limit_mode = str(limit_mode)
        self.limits_rad = get_joint_limits_rad(limit_mode=self.limit_mode)
        self.comfort_limits_rad = get_joint_limits_rad(limit_mode='comfort')

        import torch
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.scene import Cuboid, Scene

        self._torch = torch
        self._Scene = Scene
        self._Cuboid = Cuboid

        t_build0 = time.perf_counter()
        robot_dict, urdf_path, fidelity_audit = build_curobo_robot_config_dict(
            limit_mode=self.limit_mode,
            tool_frames=['xarm_link6'],
            collision_sphere_buffer=collision_sphere_buffer,
        )
        self.urdf_path = urdf_path
        self.fidelity_audit = fidelity_audit

        # 构造占位空场景（1 个远离工作区的占位盒），后续按用例原地 update_world
        dummy_scene = Scene(
            cuboid=[Cuboid(name='__dummy_far__', dims=[0.05, 0.05, 0.05], pose=[0.0, 0.0, -5.0, 1.0, 0.0, 0.0, 0.0])]
        )
        mp_cfg = MotionPlannerCfg.create(
            robot=robot_dict,
            scene_model=dummy_scene,
            collision_cache={'cuboid': int(max_cuboids)},
            self_collision_check=True,
            num_ik_seeds=int(num_ik_seeds),
            num_trajopt_seeds=int(num_trajopt_seeds),
            position_tolerance=float(position_tolerance),
            orientation_tolerance=float(orientation_tolerance),
            use_cuda_graph=bool(use_cuda_graph),
            optimizer_collision_activation_distance=float(optimizer_collision_activation_distance),
            interpolation_dt=float(interpolation_dt),
            interpolation_buffer_size=500,
        )
        self.planner = MotionPlanner(mp_cfg)
        torch.cuda.synchronize()
        self.build_time_s = round(time.perf_counter() - t_build0, 3)

        t_warm0 = time.perf_counter()
        if warmup_iterations > 0:
            self.planner.warmup(enable_graph=True, num_warmup_iterations=int(warmup_iterations))
            torch.cuda.synchronize()
        self.warmup_time_s = round(time.perf_counter() - t_warm0, 3)

        self._scene_signature: str | None = None
        self._loaded_target_obstacle_name: str | None = None

    def destroy(self):
        if getattr(self, 'planner', None) is not None:
            self.planner.destroy()
            self.planner = None

    def _set_finger_gap(self, finger_gap_m: float):
        """原地更新 GPU 上左右平行指碰撞球坐标（IK / TrajOpt / PRM 共享同一张量，零重编译）。"""
        lf, rf = compute_parallel_finger_spheres_in_link6(finger_gap_m)
        kcfg = self.planner.kinematics.config.kinematics_config
        kcfg.update_link_spheres('xarm_left_finger', self._torch.as_tensor(lf, device='cuda', dtype=self._torch.float32))
        kcfg.update_link_spheres('xarm_right_finger', self._torch.as_tensor(rf, device='cuda', dtype=self._torch.float32))

    def _set_attached_object(self, held_spec: HeldObjectSpec | None, *, bottom_trim_m: float = 0.0):
        """原地更新或禁用 `attached_object` 持物扫掠碰撞球。"""
        kcfg = self.planner.kinematics.config.kinematics_config
        if held_spec is None:
            kcfg.disable_link_spheres('attached_object')
            return
        sph = compute_held_object_spheres_in_link6(
            held_spec.local_min,
            held_spec.local_max,
            held_spec.T_link6_obj,
            max_spheres=ATTACHED_OBJECT_MAX_SPHERES,
            bottom_trim_m=bottom_trim_m,
        )
        kcfg.update_link_spheres('attached_object', self._torch.as_tensor(sph, device='cuda', dtype=self._torch.float32))

    def load_scene_from_validator(
        self,
        validator: UsdCollisionValidator,
        base_pose: tuple[float, float, float],
        scene_body_poses: dict[str, np.ndarray] | None = None,
        *,
        exclude_scene_prefixes: tuple[str, ...] = (),
        online_target_spec: Any = None,
        online_target_world_pose: np.ndarray | None = None,
        force: bool = False,
    ) -> int:
        """将与自研规划器完全一致的场景碰撞 OBB 表转换到 `base_footprint` 系并载入 cuRobo。"""
        T_bw = _se2_world_to_base(base_pose)
        R_bw = T_bw[:3, :3]
        t_bw = T_bw[:3, 3]
        body_poses = scene_body_poses or {}

        cuboids = []
        sig_entries: list[tuple[str, list[float], list[float]]] = []
        for idx, sh in enumerate(validator.scene_shapes):
            p_str = str(sh.get('path', f'obs_{idx}'))
            if any(p_str.startswith(pref) for pref in exclude_scene_prefixes):
                continue
            if 'local_min' not in sh:
                continue
            c_w, R_w, h_w = world_box(sh, body_poses)
            c_b = R_bw @ c_w + t_bw
            R_b = R_bw @ R_w
            q_b = _canonicalize_quat_wxyz(_rotmat_to_wxyz(R_b))
            dims = [max(0.004, float(2.0 * h)) for h in h_w]
            cname = f's_{idx:03d}'
            pose7 = [float(c_b[0]), float(c_b[1]), float(c_b[2]), float(q_b[0]), float(q_b[1]), float(q_b[2]), float(q_b[3])]
            cuboids.append(self._Cuboid(name=cname, dims=dims, pose=pose7))
            sig_entries.append((cname, dims, pose7))

        # 可选：在 free_to_pregrasp 阶段加入在线估计的目标代理盒，进入 approach/extract 时关闭该单个盒
        self._loaded_target_obstacle_name = None
        if online_target_spec is not None and online_target_world_pose is not None:
            T_t = np.asarray(online_target_world_pose, dtype=np.float64)
            if online_target_spec.shape == 'cuboid':
                dims_t = [max(0.008, float(v)) for v in online_target_spec.size]
            elif online_target_spec.shape == 'cylinder':
                d_cyl = max(0.008, float(2.0 * online_target_spec.radius))
                dims_t = [d_cyl, d_cyl, max(0.008, float(online_target_spec.size[2]))]
            else:
                dims_t = [0.05, 0.05, 0.05]
            c_b = R_bw @ T_t[:3, 3] + t_bw
            q_b = _canonicalize_quat_wxyz(_rotmat_to_wxyz(R_bw @ T_t[:3, :3]))
            tname = 'online_target_proxy'
            pose7 = [float(c_b[0]), float(c_b[1]), float(c_b[2]), float(q_b[0]), float(q_b[1]), float(q_b[2]), float(q_b[3])]
            cuboids.append(self._Cuboid(name=tname, dims=dims_t, pose=pose7))
            self._loaded_target_obstacle_name = tname
            sig_entries.append((tname, dims_t, pose7))

        if not cuboids:
            cuboids.append(self._Cuboid(name='__dummy_far__', dims=[0.05, 0.05, 0.05], pose=[0.0, 0.0, -5.0, 1.0, 0.0, 0.0, 0.0]))

        # 修复 exp13/exp14 遗留缺陷：签名同时包含尺寸、平移与规范化四元数旋转，杜绝原地旋转漏更新
        sig = compute_cuboid_scene_signature(base_pose, sig_entries, include_rotation=True)
        if not force and sig == self._scene_signature:
            return len(cuboids)

        self.planner.clear_scene_cache()
        self.planner.update_world(self._Scene(cuboid=cuboids))
        self._scene_signature = sig
        return len(cuboids)

    def _set_target_proxy_enabled(self, enabled: bool):
        if self._loaded_target_obstacle_name is not None and self.planner.scene_collision_checker is not None:
            self.planner.scene_collision_checker.enable_obstacle(
                self._loaded_target_obstacle_name, enable=bool(enabled), env_idx=0,
            )

    def _make_goal_tool_pose_base(self, base_pose: tuple[float, float, float], p_w: np.ndarray, R_w: np.ndarray):
        from curobo.types import GoalToolPose

        T_bw = _se2_world_to_base(base_pose)
        p_b = T_bw[:3, :3] @ np.asarray(p_w, dtype=np.float64) + T_bw[:3, 3]
        R_b = T_bw[:3, :3] @ np.asarray(R_w, dtype=np.float64)
        q_b = _rotmat_to_wxyz(R_b)
        return GoalToolPose(
            tool_frames=['xarm_link6'],
            position=self._torch.tensor([[[[[float(p_b[0]), float(p_b[1]), float(p_b[2])]]]]], device='cuda', dtype=self._torch.float32),
            quaternion=self._torch.tensor([[[[[float(q_b[0]), float(q_b[1]), float(q_b[2]), float(q_b[3])]]]]], device='cuda', dtype=self._torch.float32),
        )

    def _make_joint_state(self, q_np: np.ndarray):
        from curobo.types import JointState

        q_t = self._torch.as_tensor(np.asarray(q_np, dtype=np.float32).reshape(1, 6), device='cuda', dtype=self._torch.float32)
        return JointState.from_position(q_t, joint_names=list(self.planner.joint_names))

    def solve_ik_branches(
        self,
        eef_pos_w: np.ndarray,
        eef_R_w: np.ndarray,
        base_pose: tuple[float, float, float],
        *,
        q_seed: np.ndarray | None = None,
        return_seeds: int = 32,
        branch_tol_rad: float = 0.15,
    ) -> list[np.ndarray]:
        """利用 cuRobo GPU 并行 IK 返回全部去重后的不同碰撞无碰关节分支（用于多 IK 分支分析）。"""
        goal = self._make_goal_tool_pose_base(base_pose, eef_pos_w, eef_R_w)
        cur_js = self._make_joint_state(q_seed) if q_seed is not None else None
        res = self.planner.ik_solver.solve_pose(goal, return_seeds=int(return_seeds), current_state=cur_js)
        succ = res.success.view(-1).detach().cpu().numpy().astype(bool)
        if not succ.any():
            return []
        sols = res.solution.view(-1, 6).detach().cpu().numpy().astype(np.float64)[succ]
        # 按距舒适区间中心/零腕扭转排序并去重
        uniq: list[np.ndarray] = []
        for s in sols:
            if all(float(np.max(np.abs(s - u))) > branch_tol_rad for u in uniq):
                uniq.append(s)
        return uniq

    def plan_pose_free(
        self,
        q_start: np.ndarray,
        eef_pos_w: np.ndarray,
        eef_R_w: np.ndarray,
        base_pose: tuple[float, float, float],
        *,
        max_attempts: int = 4,
        enable_graph_attempt: int = 1,
    ) -> tuple[bool, np.ndarray | None, float]:
        """单段自由空间/绕障位姿规划（带 CUDA 同步计时）。"""
        from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria

        self.planner.update_tool_pose_criteria({'xarm_link6': ToolPoseCriteria()})
        goal = self._make_goal_tool_pose_base(base_pose, eef_pos_w, eef_R_w)
        q_js = self._make_joint_state(q_start)
        self._torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = self.planner.plan_pose(
            goal,
            q_js,
            use_implicit_goal=True,
            max_attempts=int(max_attempts),
            enable_graph_attempt=int(enable_graph_attempt),
        )
        self._torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if res is not None and res.success is not None and bool(res.success.any()):
            return True, _extract_interpolated_np(res), dt_ms
        return False, None, dt_ms

    def _plan_cartesian_linear(
        self,
        q_start: np.ndarray,
        eef_pos_w: np.ndarray,
        eef_R_w: np.ndarray,
        base_pose: tuple[float, float, float],
        *,
        axis: str = 'z',
        in_tool_frame: bool = True,
        non_terminal_scale: float = 0.8,
        max_attempts: int = 3,
    ) -> tuple[bool, np.ndarray | None, float]:
        """规划保持末端姿态与直线约束的局部插入/微抬/抽出轨迹。"""
        from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria

        if in_tool_frame:
            crit = ToolPoseCriteria.linear_motion(
                axis=axis,
                non_terminal_scale=non_terminal_scale,
                project_distance_to_goal=True,
            )
        else:
            # 世界/底盘坐标系下保持末端姿态不变且沿指定轴平移（适合纯水平抽出或竖直微抬）
            crit = ToolPoseCriteria.linear_motion(
                axis=axis,
                non_terminal_scale=non_terminal_scale,
                project_distance_to_goal=False,
            )
        self.planner.update_tool_pose_criteria({'xarm_link6': crit})
        goal = self._make_goal_tool_pose_base(base_pose, eef_pos_w, eef_R_w)
        q_js = self._make_joint_state(q_start)
        self._torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = self.planner.plan_pose(
            goal,
            q_js,
            use_implicit_goal=True,
            max_attempts=int(max_attempts),
            enable_graph_attempt=int(max_attempts) + 1,  # 局部直线段不做全局 PRM 绕行
        )
        self._torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        # 恢复标准末端准则
        self.planner.update_tool_pose_criteria({'xarm_link6': ToolPoseCriteria()})
        if res is not None and res.success is not None and bool(res.success.any()):
            return True, _extract_interpolated_np(res), dt_ms
        return False, None, dt_ms

    def plan_grasp(
        self,
        current_q: np.ndarray,
        grasp: GraspPose6D,
        base_pose: tuple[float, float, float],
        *,
        validator: UsdCollisionValidator,
        scene_body_poses: dict[str, np.ndarray] | None = None,
        target_prim_prefix: str = '',
        target_object_spec: Any = None,
        target_world_pose: np.ndarray | None = None,
        pregrasp_clearance_m: float = 0.005,
        approach_clearance_m: float = 0.003,
        extract_clearance_m: float = 0.003,
        allowed_flips: tuple[bool, ...] = (False, True),
        held_object_proxy_source: str = 'none_unchecked',
        require_held_object_check: bool = True,
        check_closing_sweep: bool = True,
        max_free_attempts: int = 4,
        enable_graph_attempt: int = 1,
        include_target_in_pregrasp_scene: bool = True,
        reload_scene: bool = True,
    ) -> CuRoboGraspPlanResult:
        """完整多阶段 cuRobo 抓取与货架持物抽出规划 + 独立 UsdCollisionValidator 全轨迹 OBB 复核。"""
        t_total0 = time.perf_counter()
        body_poses = scene_body_poses or {}
        excl = (target_prim_prefix,) if target_prim_prefix else ()
        pre_gap_m = grasp.resolved_pregrasp_opening_m()
        q_cur = np.asarray(current_q, dtype=np.float64)

        # 0) 核查 q_start 是否位于本规划器关节限位内（如 q_home 在 q2/q3 超出舒适区间，先执行受控展开至 Q_READY_COMFORT_RAD）
        in_lims = bool(
            np.all(q_cur >= self.limits_rad[:, 0] - 1e-4)
            and np.all(q_cur <= self.limits_rad[:, 1] + 1e-4)
        )
        used_home_unfold = not in_lims
        unfold_val: ValidationResult | None = None
        if used_home_unfold:
            q_plan_start = Q_READY_COMFORT_RAD.copy()
            # 用独立 OBB 校验器验证 q_cur -> q_ready_comfort 无碰展开
            unfold_val = validator.check_path(
                q_cur, q_plan_start, base_pose, body_poses,
                exclude_scene_prefixes=(), stage='unfold_from_home',
                external_clearance_m=pregrasp_clearance_m,
                finger_gap_m=pre_gap_m,
            )
            if not unfold_val.valid:
                return CuRoboGraspPlanResult(
                    curobo_success=False,
                    independent_audit_valid=False,
                    valid=False,
                    reason=unfold_val.reason,
                    failure_stage='L3_home_unfold',
                    flipped_180=False,
                    used_home_unfold=True,
                    tcp_pos_err_m=1.0,
                    tcp_rot_err_deg=180.0,
                    min_joint_margin_deg=0.0,
                    unfold_validation=unfold_val,
                    timings_ms={'total_ms': round((time.perf_counter() - t_total0) * 1000.0, 2)},
                )
        else:
            q_plan_start = np.clip(q_cur, self.limits_rad[:, 0] + 1e-4, self.limits_rad[:, 1] - 1e-4)

        # 1) 载入与自研完全一致的在线场景（不含真值动态物体；free_to_pregrasp 可选启用在线目标代理盒）
        t_sc0 = time.perf_counter()
        if reload_scene:
            self.load_scene_from_validator(
                validator,
                base_pose,
                body_poses,
                exclude_scene_prefixes=excl,
                online_target_spec=(target_object_spec if include_target_in_pregrasp_scene else None),
                online_target_world_pose=(target_world_pose if include_target_in_pregrasp_scene else None),
            )
        scene_load_ms = (time.perf_counter() - t_sc0) * 1000.0

        app = np.asarray(grasp.approach_dir_w, dtype=np.float64)
        app /= max(float(np.linalg.norm(app)), 1e-9)
        eef_grasp_w = grasp.eef_position_w()
        eef_pre_w = eef_grasp_w - app * float(grasp.pregrasp_backoff_m)
        eef_lift_w = eef_grasp_w + np.array([0.0, 0.0, float(grasp.lift_height_m)])

        best_res: CuRoboGraspPlanResult | None = None

        for flip in allowed_flips:
            R_w = grasp.rotation_matrix(flip_180=bool(flip))
            stage_status: dict[str, str] = {}
            segs: dict[str, np.ndarray] = {}
            if used_home_unfold:
                segs['unfold_from_home'] = np.linspace(q_cur, q_plan_start, 15)

            t_curobo_ms = 0.0
            self._set_finger_gap(pre_gap_m)
            self._set_attached_object(None)
            self._set_target_proxy_enabled(True)

            # Stage A: q_plan_start -> q_pregrasp (全环境 + 在线目标代理 + PRM 绕障 + B-spline 轨迹优化)
            ok_pre, traj_pre, dt_pre = self.plan_pose_free(
                q_plan_start, eef_pre_w, R_w, base_pose,
                max_attempts=max_free_attempts,
                enable_graph_attempt=enable_graph_attempt,
            )
            t_curobo_ms += dt_pre
            stage_status['free_to_pregrasp'] = 'ok' if ok_pre else 'failed'
            if not ok_pre or traj_pre is None:
                cand = CuRoboGraspPlanResult(
                    curobo_success=False, independent_audit_valid=False, valid=False,
                    reason='curobo_pregrasp_plan_failed', failure_stage='L3_transit_pregrasp',
                    flipped_180=bool(flip), used_home_unfold=used_home_unfold,
                    tcp_pos_err_m=1.0, tcp_rot_err_deg=180.0, min_joint_margin_deg=0.0,
                    segments=segs, unfold_validation=unfold_val,
                    timings_ms={'scene_ms': round(scene_load_ms, 2), 'curobo_ms': round(t_curobo_ms, 2)},
                    curobo_stage_status=stage_status,
                )
                if best_res is None:
                    best_res = cand
                continue
            segs['free_to_pregrasp'] = traj_pre
            q_pre_end = traj_pre[-1]

            # Stage B: q_pregrasp -> q_grasp (沿工具 +Z 直线插入；仅禁用在线目标代理本身，保留全部手指/掌部对货架和邻物碰撞!)
            self._set_target_proxy_enabled(False)
            ok_app, traj_app, dt_app = self._plan_cartesian_linear(
                q_pre_end, eef_grasp_w, R_w, base_pose,
                axis='z', in_tool_frame=True, non_terminal_scale=0.8, max_attempts=3,
            )
            t_curobo_ms += dt_app
            stage_status['approach_linear'] = 'ok' if ok_app else 'failed'
            if not ok_app or traj_app is None:
                cand = CuRoboGraspPlanResult(
                    curobo_success=False, independent_audit_valid=False, valid=False,
                    reason='curobo_approach_plan_failed', failure_stage='L4_approach',
                    flipped_180=bool(flip), used_home_unfold=used_home_unfold,
                    tcp_pos_err_m=1.0, tcp_rot_err_deg=180.0, min_joint_margin_deg=0.0,
                    segments=segs, unfold_validation=unfold_val,
                    timings_ms={'scene_ms': round(scene_load_ms, 2), 'curobo_ms': round(t_curobo_ms, 2)},
                    curobo_stage_status=stage_status,
                )
                if best_res is None or best_res.failure_stage == 'L3_transit_pregrasp':
                    best_res = cand
                continue
            segs['approach_linear'] = traj_app
            q_grasp_end = traj_app[-1]

            # 构造 HeldObjectSpec（用于 cuRobo 持物球体 + 独立 OBB 复核）
            held_spec: HeldObjectSpec | None = None
            held_checked = False
            held_src = 'none_unchecked'
            if target_object_spec is not None and target_world_pose is not None:
                T_l6 = validator.link6_world_pose(base_pose, q_grasp_end)
                held_spec = make_held_object_spec(target_object_spec, T_l6, target_world_pose)
                held_checked = True
                held_src = held_object_proxy_source or 'caller_provided'

            # Stage D: 持物微抬 -> 水平/斜向抽出货架 -> 架外抬升（切换闭合指宽 + 附着持物球体！）
            self._set_finger_gap(grasp.grasp_width_m)
            retract_ok = True
            retract_fail_stage = ''
            retract_fail_reason = ''

            if grasp.retract_mode == 'shelf_extract':
                # D1) 微抬离支撑面（+Z_world = micro_lift_m；起步对底面微缩 8 mm 避免静置零净空）
                self._set_attached_object(held_spec, bottom_trim_m=0.008)
                eef_micro_w = eef_grasp_w + np.array([0.0, 0.0, float(grasp.micro_lift_m)])
                ok_ml, traj_ml, dt_ml = self._plan_cartesian_linear(
                    q_grasp_end, eef_micro_w, R_w, base_pose,
                    axis='z', in_tool_frame=False, non_terminal_scale=0.6, max_attempts=3,
                )
                t_curobo_ms += dt_ml
                stage_status['micro_lift'] = 'ok' if ok_ml else 'failed'
                if not ok_ml or traj_ml is None:
                    retract_ok = False
                    retract_fail_stage = 'L4_micro_lift'
                    retract_fail_reason = 'curobo_micro_lift_failed'
                else:
                    segs['micro_lift'] = traj_ml
                    q_ml_end = traj_ml[-1]

                    # D2) 持物水平/沿走廊抽出货架（完整无裁剪持物球体！）
                    self._set_attached_object(held_spec, bottom_trim_m=0.0)
                    cur_tcp_x = float(grasp.grasp_center_w[0])
                    target_out_x = min(cur_tcp_x, float(grasp.extract_clear_x_m))
                    dx_needed = max(0.0, cur_tcp_x - target_out_x)
                    app_xy_norm = math.hypot(float(app[0]), float(app[1]))
                    if app_xy_norm > 0.15 and float(app[0]) > 0.10:
                        ux = -float(app[0]) / app_xy_norm
                        uy = -float(app[1]) / app_xy_norm
                        path_len = dx_needed / max(abs(ux), 0.70)
                        ext_vec = np.array([ux * path_len, uy * path_len, 0.0], dtype=np.float64)
                    else:
                        ext_vec = np.array([-dx_needed, 0.0, 0.0], dtype=np.float64)

                    eef_ext_w = eef_micro_w + ext_vec
                    # 若斜向抽出（含 Y 分量），先按保姿态自由优化（可绕侧障）；若纯 -X 抽出，按 X 直线约束
                    is_oblique_ext = abs(float(ext_vec[1])) > 0.015
                    if is_oblique_ext:
                        from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria
                        # 约束 Z 高度与末端姿态稳定，允许 X/Y 沿斜向直线或微绕
                        crit_ext = ToolPoseCriteria(
                            terminal_pose_axes_weight_factor=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                            non_terminal_pose_axes_weight_factor=[0.0, 0.0, 0.6, 0.6, 0.6, 0.6],
                            project_distance_to_goal=False,
                        )
                        self.planner.update_tool_pose_criteria({'xarm_link6': crit_ext})
                        goal_ext = self._make_goal_tool_pose_base(base_pose, eef_ext_w, R_w)
                        self._torch.cuda.synchronize()
                        t_e0 = time.perf_counter()
                        res_ext = self.planner.plan_pose(
                            goal_ext, self._make_joint_state(q_ml_end),
                            use_implicit_goal=True, max_attempts=3, enable_graph_attempt=2,
                        )
                        self._torch.cuda.synchronize()
                        dt_ext = (time.perf_counter() - t_e0) * 1000.0
                        self.planner.update_tool_pose_criteria({'xarm_link6': ToolPoseCriteria()})
                        ok_ext = bool(res_ext is not None and res_ext.success is not None and res_ext.success.any())
                        traj_ext = _extract_interpolated_np(res_ext) if ok_ext else None
                    else:
                        ok_ext, traj_ext, dt_ext = self._plan_cartesian_linear(
                            q_ml_end, eef_ext_w, R_w, base_pose,
                            axis='x', in_tool_frame=False, non_terminal_scale=0.6, max_attempts=3,
                        )
                    t_curobo_ms += dt_ext
                    stage_status['shelf_extract'] = 'ok' if ok_ext else 'failed'
                    if not ok_ext or traj_ext is None:
                        retract_ok = False
                        retract_fail_stage = 'L4_shelf_extract'
                        retract_fail_reason = 'curobo_shelf_extract_failed'
                    else:
                        segs['shelf_extract'] = traj_ext
                        q_ext_end = traj_ext[-1]

                        # D3) 架外抬升至 post_extract_lift_m
                        if float(grasp.post_extract_lift_m) > float(grasp.micro_lift_m) + 1e-3:
                            eef_post_w = eef_ext_w + np.array([
                                0.0, 0.0, float(grasp.post_extract_lift_m) - float(grasp.micro_lift_m),
                            ])
                            ok_pl, traj_pl, dt_pl = self._plan_cartesian_linear(
                                q_ext_end, eef_post_w, R_w, base_pose,
                                axis='z', in_tool_frame=False, non_terminal_scale=0.5, max_attempts=3,
                            )
                            t_curobo_ms += dt_pl
                            stage_status['post_lift'] = 'ok' if ok_pl else 'failed'
                            if not ok_pl or traj_pl is None:
                                retract_ok = False
                                retract_fail_stage = 'L4_post_lift'
                                retract_fail_reason = 'curobo_post_lift_failed'
                            else:
                                segs['post_lift'] = traj_pl
                        else:
                            stage_status['post_lift'] = 'skipped_same_height'
            else:
                # vertical retract (开放桌面)
                self._set_attached_object(held_spec, bottom_trim_m=0.008)
                ok_l, traj_l, dt_l = self._plan_cartesian_linear(
                    q_grasp_end, eef_lift_w, R_w, base_pose,
                    axis='z', in_tool_frame=False, non_terminal_scale=0.6, max_attempts=3,
                )
                t_curobo_ms += dt_l
                stage_status['post_lift'] = 'ok' if ok_l else 'failed'
                if not ok_l or traj_l is None:
                    retract_ok = False
                    retract_fail_stage = 'L4_post_lift'
                    retract_fail_reason = 'curobo_vertical_lift_failed'
                else:
                    segs['post_lift'] = traj_l

            # 清理附着球体
            self._set_attached_object(None)

            if not retract_ok:
                cand = CuRoboGraspPlanResult(
                    curobo_success=False, independent_audit_valid=False, valid=False,
                    reason=retract_fail_reason, failure_stage=retract_fail_stage,
                    flipped_180=bool(flip), used_home_unfold=used_home_unfold,
                    tcp_pos_err_m=1.0, tcp_rot_err_deg=180.0, min_joint_margin_deg=0.0,
                    segments=segs, unfold_validation=unfold_val,
                    held_object_checked=held_checked, held_object_proxy_source=held_src,
                    timings_ms={'scene_ms': round(scene_load_ms, 2), 'curobo_ms': round(t_curobo_ms, 2)},
                    curobo_stage_status=stage_status,
                )
                if best_res is None or not best_res.curobo_success:
                    best_res = cand
                continue

            # ------------------------------------------------------------------
            # 独立安全复核：用项目原 UsdCollisionValidator（15 轴 OBB SAT + 闭合扫掠 + 持物 OBB）
            # 逐段全轨迹检验，与自研规划器口径 100% 对齐！
            # ------------------------------------------------------------------
            t_aud0 = time.perf_counter()

            # 1) TCP 到达精度检验
            T6_g = validator.link6_world_pose(base_pose, q_grasp_end)
            tcp_actual_w = T6_g[:3, 3] + T6_g[:3, 2] * float(grasp.tcp_offset_z_m)
            tcp_pos_err = float(np.linalg.norm(tcp_actual_w - np.asarray(grasp.grasp_center_w)))
            tcp_rot_err_deg = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(R_w @ T6_g[:3, :3].T))))

            # 2) 全轨迹舒适限位与腕部绕转审计
            comfort_metrics = compute_trajectory_comfort_metrics(
                segs, self.comfort_limits_rad, exclude_unfold_from_comfort_check=True,
            )

            # 3) L3: free_to_pregrasp (预开口宽度，无排除)
            pre_wps = _downsample_waypoints(segs['free_to_pregrasp'], max_step_rad=0.05)
            pre_val = validator.check_waypoint_path(
                pre_wps, base_pose, body_poses,
                exclude_scene_prefixes=(), stage='curobo_pregrasp',
                max_step_rad=0.04, external_clearance_m=pregrasp_clearance_m,
                finger_gap_m=pre_gap_m,
            )

            # 4) L4a: approach_linear (预开口宽度，仅排除目标前缀)
            app_wps = _downsample_waypoints(segs['approach_linear'], max_step_rad=0.04)
            v_app = validator.check_waypoint_path(
                app_wps, base_pose, body_poses,
                exclude_scene_prefixes=excl, stage='curobo_approach',
                max_step_rad=0.03, external_clearance_m=approach_clearance_m,
                finger_gap_m=pre_gap_m,
            )

            # 5) L4a+: closing sweep 邻物夹击检查（禁止伪造 valid=True 的跳过结果）
            if check_closing_sweep:
                close_val = validator.check_gripper_closing_sweep(
                    q_grasp_end, base_pose, body_poses,
                    pregrasp_opening_m=pre_gap_m,
                    exclude_scene_prefixes=excl,
                    external_clearance_m=approach_clearance_m,
                    stage='curobo_closing_sweep',
                )
            else:
                close_val = None

            # 6) L4b: 持物微抬 -> 抽出 -> 架外抬升（闭合指宽 + 完整无裁剪 HeldObjectSpec OBB！）
            ext_vals: list[ValidationResult] = []
            if 'micro_lift' in segs:
                ml_wps = _downsample_waypoints(segs['micro_lift'], max_step_rad=0.04)
                # B-spline 起步加速度平滑，前几个细分点距底板仍在 0~3 mm；
                # 对齐自研 q_grasp->q_micro 语义：逐段检查全臂/手指及持物对非底板障碍，末段末点严格检底板净空。
                ml_sub_vals: list[ValidationResult] = []
                for si in range(len(ml_wps) - 1):
                    is_last_seg = (si == len(ml_wps) - 2)
                    if is_last_seg:
                        v_ml = validator.check_path(
                            ml_wps[si], ml_wps[si + 1], base_pose, body_poses,
                            exclude_scene_prefixes=excl, stage=f'curobo_micro_lift_seg{si}',
                            max_step_rad=0.03, external_clearance_m=extract_clearance_m,
                            finger_gap_m=grasp.grasp_width_m,
                            held_object=held_spec,
                            held_allow_start_support_contact=True,
                        )
                    else:
                        # 仅对底板做“起离期豁免”（仍严格检查机械臂/双指对底板、以及持物对顶板/侧壁/邻物）
                        v_ml_arm = validator.check_path(
                            ml_wps[si], ml_wps[si + 1], base_pose, body_poses,
                            exclude_scene_prefixes=excl, stage=f'curobo_micro_lift_arm_seg{si}',
                            max_step_rad=0.03, external_clearance_m=extract_clearance_m,
                            finger_gap_m=grasp.grasp_width_m,
                            held_object=None,
                        )
                        v_ml_held = validator.check_path(
                            ml_wps[si], ml_wps[si + 1], base_pose, body_poses,
                            exclude_scene_prefixes=(*excl, '/World/Scene/Table/Top', '/World/Scene/Shelf/Floor'),
                            stage=f'curobo_micro_lift_held_seg{si}',
                            max_step_rad=0.03, external_clearance_m=extract_clearance_m,
                            finger_gap_m=grasp.grasp_width_m,
                            held_object=held_spec,
                        )
                        v_ml = v_ml_arm if (not v_ml_arm.valid or v_ml_arm.min_external_clearance_m <= v_ml_held.min_external_clearance_m) else v_ml_held
                    ml_sub_vals.append(v_ml)
                if ml_sub_vals:
                    w_e = min(ml_sub_vals, key=lambda x: x.min_external_clearance_m)
                    w_s = min(ml_sub_vals, key=lambda x: x.min_self_clearance_m)
                    fb = next((x for x in ml_sub_vals if not x.valid), None)
                    ext_vals.append(ValidationResult(
                        valid=(fb is None),
                        min_external_clearance_m=w_e.min_external_clearance_m,
                        min_self_clearance_m=w_s.min_self_clearance_m,
                        closest_external_pair=w_e.closest_external_pair,
                        closest_self_pair=w_s.closest_self_pair,
                        samples_checked=sum(x.samples_checked for x in ml_sub_vals),
                        stage='curobo_micro_lift',
                        reason='ok' if fb is None else fb.reason,
                    ))
            if 'shelf_extract' in segs:
                se_wps = _downsample_waypoints(segs['shelf_extract'], max_step_rad=0.04)
                ext_vals.append(validator.check_waypoint_path(
                    se_wps, base_pose, body_poses,
                    exclude_scene_prefixes=excl, stage='curobo_shelf_extract',
                    max_step_rad=0.03, external_clearance_m=extract_clearance_m,
                    finger_gap_m=grasp.grasp_width_m,
                    held_object=held_spec,
                    allow_first_segment_support_contact=False,
                ))
            if 'post_lift' in segs:
                pl_wps = _downsample_waypoints(segs['post_lift'], max_step_rad=0.04)
                ext_vals.append(validator.check_waypoint_path(
                    pl_wps, base_pose, body_poses,
                    exclude_scene_prefixes=excl, stage='curobo_post_lift',
                    max_step_rad=0.03, external_clearance_m=extract_clearance_m,
                    finger_gap_m=grasp.grasp_width_m,
                    held_object=held_spec,
                    allow_first_segment_support_contact=('micro_lift' not in segs),
                ))

            if ext_vals:
                w_ext = min(ext_vals, key=lambda x: x.min_external_clearance_m)
                w_self = min(ext_vals, key=lambda x: x.min_self_clearance_m)
                f_bad = next((x for x in ext_vals if not x.valid), None)
                ext_val = ValidationResult(
                    valid=(f_bad is None),
                    min_external_clearance_m=w_ext.min_external_clearance_m,
                    min_self_clearance_m=w_self.min_self_clearance_m,
                    closest_external_pair=w_ext.closest_external_pair,
                    closest_self_pair=w_self.closest_self_pair,
                    samples_checked=sum(x.samples_checked for x in ext_vals),
                    stage='curobo_retract_audit',
                    reason='ok' if f_bad is None else f_bad.reason,
                )
            else:
                ext_val = ValidationResult(False, 0.0, 0.0, None, None, 0, 'curobo_retract_audit', 'missing_retract_segments')

            if require_held_object_check and not held_checked and ext_val.valid:
                ext_val = ValidationResult(
                    valid=False,
                    min_external_clearance_m=ext_val.min_external_clearance_m,
                    min_self_clearance_m=ext_val.min_self_clearance_m,
                    closest_external_pair=ext_val.closest_external_pair,
                    closest_self_pair=ext_val.closest_self_pair,
                    samples_checked=ext_val.samples_checked,
                    stage=ext_val.stage,
                    reason='held_object_unchecked_missing_spec',
                )

            audit_ms = (time.perf_counter() - t_aud0) * 1000.0
            total_ms = (time.perf_counter() - t_total0) * 1000.0

            tcp_ok = (tcp_pos_err <= 0.005 and tcp_rot_err_deg <= 2.5)
            comfort_ok = bool(comfort_metrics.get('op_all_within_comfort', False)) if self.limit_mode == 'comfort' else True
            close_ok = bool(
                close_val is not None
                and close_val.valid
                and str(close_val.stage) != 'closing_sweep_skipped'
                and int(close_val.samples_checked) > 0
            )
            ind_ok = bool(
                pre_val is not None and pre_val.valid
                and v_app is not None and v_app.valid
                and close_ok
                and ext_val is not None and ext_val.valid
                and (held_checked or not require_held_object_check)
                and tcp_ok
                and comfort_ok
            )

            if ind_ok:
                fail_stage = 'PASS'
                reason = 'ok'
            elif not tcp_ok:
                fail_stage = 'L2_tcp_tolerance'
                reason = f'tcp_err_exceeded(pos={tcp_pos_err*1000:.2f}mm,rot={tcp_rot_err_deg:.2f}deg)'
            elif not comfort_ok:
                fail_stage = 'L2_comfort_limit_violation'
                reason = f"comfort_limit_viol({comfort_metrics['op_max_comfort_violation_deg']:.2f}deg)"
            elif pre_val is None or not pre_val.valid:
                fail_stage = 'L3_audit_pregrasp_obb'
                reason = 'pregrasp_validation_missing' if pre_val is None else pre_val.reason
            elif v_app is None or not v_app.valid:
                fail_stage = 'L4_audit_approach_obb'
                reason = 'approach_validation_missing' if v_app is None else v_app.reason
            elif not close_ok:
                fail_stage = 'L4_closing_sweep_skipped' if close_val is None else 'L4_closing_neighbor_pinch'
                reason = 'closing_sweep_skipped' if close_val is None else close_val.reason
            else:
                fail_stage = 'L4_audit_extract_obb'
                reason = 'extract_validation_missing' if ext_val is None else ext_val.reason

            cand = CuRoboGraspPlanResult(
                curobo_success=True,
                independent_audit_valid=ind_ok,
                valid=ind_ok,
                reason=reason,
                failure_stage=fail_stage,
                flipped_180=bool(flip),
                used_home_unfold=used_home_unfold,
                tcp_pos_err_m=tcp_pos_err,
                tcp_rot_err_deg=tcp_rot_err_deg,
                min_joint_margin_deg=float(comfort_metrics.get('op_min_comfort_margin_deg', 0.0)),
                segments=segs,
                unfold_validation=unfold_val,
                pregrasp_validation=pre_val,
                approach_validation=v_app,
                closing_validation=close_val,
                extract_validation=ext_val,
                held_object_checked=held_checked,
                held_object_proxy_source=held_src,
                comfort_metrics=comfort_metrics,
                timings_ms=dict(
                    scene_ms=round(scene_load_ms, 2),
                    curobo_ms=round(t_curobo_ms, 2),
                    audit_ms=round(audit_ms, 2),
                    total_ms=round(total_ms, 2),
                ),
                curobo_stage_status=stage_status,
            )
            if best_res is None or (int(cand.valid), int(cand.curobo_success), cand.min_joint_margin_deg) > (
                int(best_res.valid), int(best_res.curobo_success), best_res.min_joint_margin_deg
            ):
                best_res = cand
            if cand.valid:
                break

        assert best_res is not None
        return best_res
