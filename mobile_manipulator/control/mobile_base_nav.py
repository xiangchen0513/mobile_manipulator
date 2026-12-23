"""M2D-1 连续物理底盘平面运动控制器（严格复用冻结 Common Action [vx, vy, wz] 与理想 task_frame 相对位姿）。

核心设计原则：
1. 严格遵循研究边界：使用 IdealSimBasePoseProvider 提供 task_frame 下的理想底盘相对位姿，
   不引入定位噪声、ICP 或实车定位模块；
2. 零瞬移真物理执行：全程通过 SimulationRuntime.submit_base_velocity([vx, vy, wz])
   在 120 Hz PhysX 物理步下驱动前进/后退、横向平移与偏航旋转，并带平滑加减速限幅，避免车体俯仰晃动；
3. 运动前双层安全保障：
   - 首先将机械臂收纳至经真实 USD 校验的紧凑行进构型 q_travel（默认 q_home，在 35 cm / 30 cm 货架
     x ∈ [0.18, 0.62], y ∈ [-0.36, +0.36], yaw ∈ [-25°, +25°] 全域净空 ≥ 20 mm）；
   - 通过 UsdCollisionValidator 连续插值校验整条 (x, y, yaw) 轨迹相对已知静态货架与已观测障碍物的最小净空，
     杜绝底盘轮组/MID360/肩部碰撞货架立柱或侧壁。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
import numpy as np

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.perception.task_frame import BasePose2D, BasePoseProvider
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator


def wrap_angle_rad(angle_rad: float) -> float:
    return math.atan2(math.sin(float(angle_rad)), math.cos(float(angle_rad)))


def compute_base_hold_velocity_body(
    current_pose_w: tuple[float, float, float],
    hold_pose_w: tuple[float, float, float],
    *,
    kp_xy: float = 4.0,
    kp_yaw: float = 4.0,
    max_v_m_s: float = 0.15,
    max_w_rad_s: float = 0.30,
    deadband_m: float = 0.0005,
    deadband_rad: float = 0.002,
) -> list[float]:
    """机械臂作业期间的纯 Common Action 电子驻车保持律：仅输出小幅 [vx, vy, wz] 抵消无摩擦轮面反作用滑动。"""
    cx, cy, cyaw = float(current_pose_w[0]), float(current_pose_w[1]), float(current_pose_w[2])
    hx, hy, hyaw = float(hold_pose_w[0]), float(hold_pose_w[1]), float(hold_pose_w[2])
    dx = hx - cx
    dy = hy - cy
    dyaw = wrap_angle_rad(hyaw - cyaw)
    if math.hypot(dx, dy) < deadband_m and abs(dyaw) < deadband_rad:
        return [0.0, 0.0, 0.0]
    c, s = math.cos(cyaw), math.sin(cyaw)
    ex_b = c * dx + s * dy
    ey_b = -s * dx + c * dy
    vx = float(np.clip(kp_xy * ex_b, -max_v_m_s, max_v_m_s))
    vy = float(np.clip(kp_xy * ey_b, -max_v_m_s, max_v_m_s))
    wz = float(np.clip(kp_yaw * dyaw, -max_w_rad_s, max_w_rad_s))
    return [vx, vy, wz]


def read_runtime_base_pose_world(runtime) -> tuple[float, float, float]:
    """读取当前仿真底盘理想世界平面位姿 (x, y, yaw_rad)。"""
    root = runtime.robot.data.root_state_w[0].detach().cpu().numpy()
    bx, by = float(root[0]), float(root[1])
    qw, qx, qy, qz = float(root[3]), float(root[4]), float(root[5]), float(root[6])
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return (bx, by, yaw)


@dataclass(frozen=True)
class BaseMotionConfig:
    """连续平面底盘闭环跟踪与安全边界参数（SI 单位）。"""
    # 允许的安全平面工作区（task_frame；留足立柱与臂肩安全余量）
    x_min_m: float = 0.16
    x_max_m: float = 0.62
    y_min_m: float = -0.38
    y_max_m: float = 0.38
    yaw_max_rad: float = math.radians(30.0)

    # 平滑速度与加速度上限（保护车体不抬头/不打滑，保持 max_rp_deg << 10°）
    max_vx_m_s: float = 0.34
    max_vy_m_s: float = 0.34
    max_wz_rad_s: float = 0.72
    max_ax_m_s2: float = 0.75
    max_ay_m_s2: float = 0.75
    max_aw_rad_s2: float = 1.80

    # 比例闭环跟踪增益与到位判据
    kp_xy: float = 2.2
    kp_yaw: float = 2.6
    pos_tol_m: float = 0.008
    yaw_tol_rad: float = math.radians(1.5)
    vel_tol_m_s: float = 0.015
    yaw_vel_tol_rad_s: float = 0.04
    settle_steps: int = 18
    timeout_s: float = 12.0

    # 连续轨迹 USD 碰撞筛查参数
    path_step_xy_m: float = 0.025
    path_step_yaw_rad: float = math.radians(4.0)
    min_external_clearance_m: float = 0.018

    # 移动前机械臂收纳速度
    arm_tuck_speed_rad_s: float = 0.85


@dataclass
class BaseMoveReport:
    """单次连续物理底盘移动完整审计报告。"""
    success: bool
    reason: str
    start_pose_task: tuple[float, float, float]
    goal_pose_task: tuple[float, float, float]
    final_pose_task: tuple[float, float, float]
    pos_err_mm: float = 0.0
    yaw_err_deg: float = 0.0
    translation_m: float = 0.0
    rotation_rad: float = 0.0
    arm_tuck_travel_rad: float = 0.0
    min_path_clearance_m: float = 10.0
    closest_path_pair: tuple[str, str] | None = None
    physical_collision: bool = False
    max_rp_deg: float = 0.0
    sim_duration_s: float = 0.0
    wall_duration_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def validate_base_pose_and_path(
    start_pose_w: tuple[float, float, float],
    goal_pose_w: tuple[float, float, float],
    q_travel: np.ndarray,
    validator: UsdCollisionValidator,
    scene_body_poses: dict[str, np.ndarray] | None = None,
    *,
    cfg: BaseMotionConfig = BaseMotionConfig(),
) -> tuple[bool, float, tuple[str, str] | None, str]:
    """用真实 USD 碰撞几何连续采样校验底盘移动路径（含轮组/MID360/收纳机械臂 vs 静态货架与已观测障碍）。"""
    gx, gy, gyaw = float(goal_pose_w[0]), float(goal_pose_w[1]), wrap_angle_rad(goal_pose_w[2])
    if not (cfg.x_min_m - 1e-4 <= gx <= cfg.x_max_m + 1e-4
            and cfg.y_min_m - 1e-4 <= gy <= cfg.y_max_m + 1e-4
            and abs(gyaw) <= cfg.yaw_max_rad + 1e-4):
        return False, -1.0, None, f'goal_out_of_workspace({gx:.3f},{gy:.3f},{math.degrees(gyaw):.1f}deg)'

    sx, sy, syaw = float(start_pose_w[0]), float(start_pose_w[1]), wrap_angle_rad(start_pose_w[2])
    dist = math.hypot(gx - sx, gy - sy)
    dyaw = wrap_angle_rad(gyaw - syaw)
    n_steps = max(
        2,
        int(math.ceil(dist / max(cfg.path_step_xy_m, 0.005))) + 1,
        int(math.ceil(abs(dyaw) / max(cfg.path_step_yaw_rad, 0.02))) + 1,
    )
    q_arr = np.asarray(q_travel, dtype=np.float64)
    poses_map = dict(scene_body_poses or {})
    min_clr = float('inf')
    closest_pair = None
    for i in range(n_steps):
        alpha = i / max(1, n_steps - 1)
        px = sx + alpha * (gx - sx)
        py = sy + alpha * (gy - sy)
        pyaw = wrap_angle_rad(syaw + alpha * dyaw)
        v = validator.check_path(
            q_arr,
            q_arr,
            (px, py, pyaw),
            poses_map,
            stage='base_travel',
            external_clearance_m=cfg.min_external_clearance_m,
            self_clearance_m=-0.01,
        )
        if v.min_external_clearance_m < min_clr:
            min_clr = v.min_external_clearance_m
            closest_pair = v.closest_external_pair
        if not v.valid:
            return False, float(min_clr), closest_pair, f'base_path_collision_risk({min_clr*1000:.1f}mm:{closest_pair})'
    return True, float(min_clr if math.isfinite(min_clr) else 10.0), closest_pair, 'ok'


def move_base_continuous(
    runtime,
    pose_provider: BasePoseProvider,
    goal_pose_task: BasePose2D | tuple[float, float, float],
    *,
    validator: UsdCollisionValidator | None = None,
    scene_body_poses: dict[str, np.ndarray] | None = None,
    q_travel: np.ndarray | None = None,
    cfg: BaseMotionConfig = BaseMotionConfig(),
    render: bool = False,
    render_every: int = 2,
) -> BaseMoveReport:
    """在 SimulationRuntime 中通过冻结 Common Action [vx, vy, wz] 连续物理移动底盘至目标位姿。

    支持前后移动、横移与偏航旋转的任意组合；全程依据 pose_provider 提供的 task_frame 理想相对位姿闭环跟踪。
    """
    t_wall0 = time.perf_counter()
    step0 = runtime.steps
    stride = max(1, int(render_every))

    if isinstance(goal_pose_task, BasePose2D):
        goal_t = BasePose2D(float(goal_pose_task.x), float(goal_pose_task.y), wrap_angle_rad(goal_pose_task.yaw))
    else:
        goal_t = BasePose2D(float(goal_pose_task[0]), float(goal_pose_task[1]), wrap_angle_rad(goal_pose_task[2]))

    start_t = pose_provider.get_base_pose_task()
    start_w = pose_provider.task_frame.base_pose_task_to_world(start_t)
    goal_w = pose_provider.task_frame.base_pose_task_to_world(goal_t)
    q_tuck = np.asarray(
        ARM_CONTROL_CFG.initial_joint_pos if q_travel is None else q_travel,
        dtype=np.float64,
    )

    report = BaseMoveReport(
        success=False,
        reason='',
        start_pose_task=start_t.as_tuple(),
        goal_pose_task=goal_t.as_tuple(),
        final_pose_task=start_t.as_tuple(),
    )

    def _finish(ok: bool, reason: str, *, physical_collision: bool = False) -> BaseMoveReport:
        runtime.stop_base()
        cur_t = pose_provider.get_base_pose_task()
        report.success = bool(ok)
        report.reason = reason
        report.final_pose_task = cur_t.as_tuple()
        report.pos_err_mm = round(math.hypot(goal_t.x - cur_t.x, goal_t.y - cur_t.y) * 1000.0, 2)
        report.yaw_err_deg = round(abs(math.degrees(wrap_angle_rad(goal_t.yaw - cur_t.yaw))), 2)
        report.translation_m = round(report.translation_m, 4)
        report.rotation_rad = round(report.rotation_rad, 4)
        report.arm_tuck_travel_rad = round(report.arm_tuck_travel_rad, 3)
        report.physical_collision = bool(physical_collision)
        report.sim_duration_s = round((runtime.steps - step0) * runtime.dt, 3)
        report.wall_duration_s = round(time.perf_counter() - t_wall0, 3)
        return report

    # 若已在目标位姿容差内，直接跳过物理移动
    init_pos_err = math.hypot(goal_t.x - start_t.x, goal_t.y - start_t.y)
    init_yaw_err = abs(wrap_angle_rad(goal_t.yaw - start_t.yaw))
    if init_pos_err <= cfg.pos_tol_m and init_yaw_err <= cfg.yaw_tol_rad:
        return _finish(True, 'already_at_goal')

    # 1) 规划前连续 USD 路径碰撞校验（零真值泄漏：使用在线 validator）
    if validator is not None:
        ok_p, min_clr, closest_pair, p_reason = validate_base_pose_and_path(
            start_w, goal_w, q_tuck, validator, scene_body_poses, cfg=cfg,
        )
        report.min_path_clearance_m = round(min_clr, 4)
        report.closest_path_pair = closest_pair
        if not ok_p:
            return _finish(False, p_reason)

    # 2) 移动前先将机械臂平滑收纳至安全行进姿态 q_travel
    q_cur = np.asarray(runtime.actual_arm_q(), dtype=np.float64)
    if float(np.max(np.abs(q_cur - q_tuck))) > 0.06:
        if validator is not None:
            v_tuck = validator.check_path(
                q_cur, q_tuck, start_w, dict(scene_body_poses or {}),
                stage='arm_tuck_before_base_move',
                external_clearance_m=0.008,
                self_clearance_m=0.002,
            )
            if not v_tuck.valid:
                return _finish(False, f'arm_tuck_blocked:{v_tuck.reason}')
        from mobile_manipulator.tasks.grasp_executor_6dof import _move_arm_tracked
        ok_arm, arm_reason, tr_arm = _move_arm_tracked(
            runtime,
            q_tuck,
            speed=cfg.arm_tuck_speed_rad_s,
            tol=0.03,
            timeout_s=8.0,
            render=render,
            render_every=stride,
            settle_steps=8,
            base_hold_pose_w=start_w,
        )
        report.arm_tuck_travel_rad += tr_arm
        if not ok_arm:
            return _finish(
                False,
                f'arm_tuck_failed:{arm_reason}',
                physical_collision=(arm_reason == 'contact_safety_stop'),
            )

    # 3) 120 Hz 连续物理底盘闭环跟踪（task_frame 误差 -> body frame [vx, vy, wz] + 平滑加速度限幅）
    dt = float(runtime.dt)
    max_steps = int(math.ceil(cfg.timeout_s / dt))
    prev_cmd = np.zeros(3, dtype=np.float64)
    prev_pose = pose_provider.get_base_pose_task()
    max_rp = 0.0
    reached = False

    for step_i in range(max_steps):
        cur = pose_provider.get_base_pose_task()
        dx_t = goal_t.x - cur.x
        dy_t = goal_t.y - cur.y
        dyaw = wrap_angle_rad(goal_t.yaw - cur.yaw)
        dist = math.hypot(dx_t, dy_t)

        # 累计实际底盘物理位移与偏航转角
        report.translation_m += math.hypot(cur.x - prev_pose.x, cur.y - prev_pose.y)
        report.rotation_rad += abs(wrap_angle_rad(cur.yaw - prev_pose.yaw))
        prev_pose = cur

        # 将 task_frame 位置误差投影至当前机器人本体坐标系 (body frame)
        c, s = math.cos(cur.yaw), math.sin(cur.yaw)
        err_bx = c * dx_t + s * dy_t
        err_by = -s * dx_t + c * dy_t

        des_vx = float(np.clip(cfg.kp_xy * err_bx, -cfg.max_vx_m_s, cfg.max_vx_m_s))
        des_vy = float(np.clip(cfg.kp_xy * err_by, -cfg.max_vy_m_s, cfg.max_vy_m_s))
        # 合成线速度限幅，避免斜向叠加超速
        v_norm = math.hypot(des_vx, des_vy)
        v_cap = max(cfg.max_vx_m_s, cfg.max_vy_m_s)
        if v_norm > v_cap:
            des_vx *= v_cap / v_norm
            des_vy *= v_cap / v_norm
        des_wz = float(np.clip(cfg.kp_yaw * dyaw, -cfg.max_wz_rad_s, cfg.max_wz_rad_s))

        # 加速度平滑限幅
        dvx = float(np.clip(des_vx - prev_cmd[0], -cfg.max_ax_m_s2 * dt, cfg.max_ax_m_s2 * dt))
        dvy = float(np.clip(des_vy - prev_cmd[1], -cfg.max_ay_m_s2 * dt, cfg.max_ay_m_s2 * dt))
        dwz = float(np.clip(des_wz - prev_cmd[2], -cfg.max_aw_rad_s2 * dt, cfg.max_aw_rad_s2 * dt))
        cmd = np.array([prev_cmd[0] + dvx, prev_cmd[1] + dvy, prev_cmd[2] + dwz], dtype=np.float64)

        if dist <= cfg.pos_tol_m and abs(dyaw) <= cfg.yaw_tol_rad:
            # 进入目标容差：立即平稳减速停稳
            cmd = np.zeros(3, dtype=np.float64)
            runtime.submit_base_velocity([0.0, 0.0, 0.0])
            reached = True
            break

        runtime.submit_base_velocity(cmd.tolist())
        prev_cmd = cmd

        snap = runtime.step(render=bool(render and (step_i % stride == 0)))
        if snap is None:
            return _finish(False, 'runtime_stopped')
        rp = max(abs(math.degrees(snap['rpy'][0])), abs(math.degrees(snap['rpy'][1])))
        max_rp = max(max_rp, rp)
        report.max_rp_deg = round(max_rp, 3)

        # 检查真实物理接触安全（货架/物体碰撞立即停止并记为物理碰撞）
        if runtime.contact_safety.state != 'NORMAL':
            return _finish(False, 'base_move_contact_safety_stop', physical_collision=True)
        if getattr(runtime, 'last_runtime_safety', None):
            if runtime.last_runtime_safety.get('latched_pairs'):
                return _finish(
                    False,
                    f'base_physical_contact:{runtime.last_runtime_safety["latched_pairs"]}',
                    physical_collision=True,
                )

    # 4) 停车与稳定沉降
    runtime.stop_base()
    for j in range(max(1, int(cfg.settle_steps))):
        snap = runtime.step(render=bool(render and (j % stride == 0 or j == cfg.settle_steps - 1)))
        if snap is None:
            return _finish(False, 'runtime_stopped')
        rp = max(abs(math.degrees(snap['rpy'][0])), abs(math.degrees(snap['rpy'][1])))
        max_rp = max(max_rp, rp)
        report.max_rp_deg = round(max_rp, 3)
        if runtime.contact_safety.state != 'NORMAL':
            return _finish(False, 'base_settle_contact_safety_stop', physical_collision=True)
        if getattr(runtime, 'last_runtime_safety', None) and runtime.last_runtime_safety.get('latched_pairs'):
            return _finish(
                False,
                f'base_settle_contact:{runtime.last_runtime_safety["latched_pairs"]}',
                physical_collision=True,
            )

    final_t = pose_provider.get_base_pose_task()
    final_dist = math.hypot(goal_t.x - final_t.x, goal_t.y - final_t.y)
    final_yaw_err = abs(wrap_angle_rad(goal_t.yaw - final_t.yaw))
    if reached or (final_dist <= cfg.pos_tol_m * 1.5 and final_yaw_err <= cfg.yaw_tol_rad * 1.5):
        return _finish(True, 'ok')
    return _finish(
        False,
        f'base_move_timeout(pos_err={final_dist*1000:.1f}mm,yaw_err={math.degrees(final_yaw_err):.1f}deg)',
    )
