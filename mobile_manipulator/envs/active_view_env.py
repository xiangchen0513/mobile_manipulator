"""阶段一（固定底盘）主动观察与可抓取性优化 Gymnasium 环境。
动作空间 Discrete(6): 0..4 为 5 个宽基线观察视点 V0..V4，5 为 COMMIT 执行抓取。
观测空间 Box(31,): 仅含机器人当前视点状态、多视角视觉估计及可抓取性特征，绝不含特权真值。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import gymnasium as gym
import numpy as np

from mobile_manipulator.envs.active_view_commit import (
    evaluate_geometry_proxy_commit,
    execute_physics_grasp_commit,
)
from mobile_manipulator.perception.fusion.estimator import EstimatorConfig, MultiViewEstimator
from mobile_manipulator.tasks.graspability import GraspabilityEvaluator

# 严格关节舒适/线束安全约束下（|q1|<=46°, q2 in [-55°,-25°], 肘上 q3 in [-93°,-45°], |q4|<=38°, |q6|<=50°）
# 离线验证的 50cm 桌面（base_x=0.50m）5 个自然直立宽基线前向视点（deg），所有视点及两两切换均离桌 >=4cm
DEFAULT_BASE_POSE = (0.50, 0.0, 0.0)
VIEWPOINTS_DEG = (
    ('V0_center',     (-10.9, -55.0, -45.0,   8.8,  61.3, -13.9)),
    ('V1_left_wide',  ( 46.0, -38.9, -65.4, -38.0, 101.4,  50.0)),
    ('V2_right_wide', (-46.0, -28.5, -73.0,  38.0, 100.5, -50.0)),
    ('V3_left_high',  ( 45.6, -33.9, -86.5, -36.0, 108.5,  50.0)),
    ('V4_right_high', (-46.0, -24.9, -92.7,  33.4, 107.7, -50.0)),
)
VIEWPOINT_NAMES = tuple(name for name, _ in VIEWPOINTS_DEG)
VIEWPOINT_Q_RAD = tuple(tuple(math.radians(a) for a in q_deg) for _, q_deg in VIEWPOINTS_DEG)
COMMIT_ACTION = len(VIEWPOINT_NAMES)  # 5

LAYOUT_CLASSES = ('clear', 'left_occluded', 'right_occluded', 'center_heavy')


@dataclass(frozen=True)
class LayoutSpec:
    layout_class: str
    target_pos: tuple[float, float, float]
    occluder_pos: tuple[float, float, float]
    base_pose: tuple[float, float, float] = DEFAULT_BASE_POSE


def sample_layout(rng: np.random.Generator, layout_class: str | None = None, *, table_height: float = 0.50) -> LayoutSpec:
    """按 4 类互补遮挡形态采样 50cm 桌面上的目标与障碍物位置。"""
    if layout_class is None:
        layout_class = str(rng.choice(LAYOUT_CLASSES))
    tz = table_height + 0.025 + 0.002
    oz = table_height + 0.060 + 0.002

    if layout_class == 'clear':
        tx = float(rng.uniform(0.99, 1.04))
        ty = float(rng.uniform(-0.07, 0.07))
        side = float(rng.choice([-1.0, 1.0]))
        ox = float(rng.uniform(0.93, 0.98))
        oy = float(np.clip(ty + side * rng.uniform(0.18, 0.24), -0.28, 0.28))
    elif layout_class == 'left_occluded':
        tx = float(rng.uniform(1.00, 1.04))
        ty = float(rng.uniform(-0.04, 0.04))
        ox = tx - float(rng.uniform(0.080, 0.095))
        oy = ty + float(rng.uniform(0.015, 0.042))
    elif layout_class == 'right_occluded':
        tx = float(rng.uniform(1.00, 1.04))
        ty = float(rng.uniform(-0.04, 0.04))
        ox = tx - float(rng.uniform(0.080, 0.095))
        oy = ty - float(rng.uniform(0.015, 0.042))
    elif layout_class == 'center_heavy':
        tx = float(rng.uniform(1.01, 1.04))
        ty = float(rng.uniform(-0.04, 0.04))
        ox = tx - float(rng.uniform(0.082, 0.095))
        oy = ty + float(rng.uniform(-0.012, 0.012))
    else:
        raise ValueError(f'Unknown layout_class: {layout_class}')

    return LayoutSpec(layout_class=layout_class, target_pos=(tx, ty, tz), occluder_pos=(ox, oy, oz))


def make_fixed_layout_pool(num_per_class: int = 8, *, seed: int = 2026) -> list[LayoutSpec]:
    """生成固定种子的独立评估布局池，确保各算法与基线在完全相同的布局上公平对比。"""
    rng = np.random.default_rng(seed)
    pool = []
    for cls in LAYOUT_CLASSES:
        for _ in range(num_per_class):
            pool.append(sample_layout(rng, cls))
    return pool


@dataclass
class ActiveViewEnvConfig:
    commit_mode: str = 'geometry_eval'  # 'geometry_eval' 或 'full_physics'
    max_view_steps: int = 4
    view_move_speed_rad_s: float = 2.2
    view_step_cost: float = -0.25
    revisit_penalty: float = -0.35
    graspability_shaping_weight: float = 0.5  # 设为 0.0 可做纯稀疏奖励消融
    success_reward: float = 10.0
    collision_penalty: float = -8.0
    miss_penalty: float = -3.0
    budget_exhaust_penalty: float = -2.5
    render_during_motion: bool = False
    fast_view_snap: bool = True  # 仅在 geometry_eval 快速训练档生效；full_physics 自动走完整物理轨迹


class ActiveViewGraspEnv(gym.Env):
    """单环境 Isaac Sim 主动观察与抓取 RL 环境（复用于训练与基线评估）。"""
    metadata = {'render_modes': []}

    def __init__(
        self,
        runtime,
        cfg: ActiveViewEnvConfig = ActiveViewEnvConfig(),
        *,
        fixed_layouts: list[LayoutSpec] | None = None,
        seed: int = 42,
    ):
        super().__init__()
        self.runtime = runtime
        self.cfg = cfg
        self.fixed_layouts = fixed_layouts
        self._fixed_idx = 0
        self.rng = np.random.default_rng(seed)

        table_h = runtime.scene.cfg.table_height if runtime.scene.cfg is not None else 0.50
        self.estimator = MultiViewEstimator(EstimatorConfig(table_height_m=table_h))
        self.grasp_eval = GraspabilityEvaluator(table_height_m=table_h)

        self.action_space = gym.spaces.Discrete(COMMIT_ACTION + 1)
        self.observation_space = gym.spaces.Box(low=-5.0, high=5.0, shape=(31,), dtype=np.float32)

        self.current_layout: LayoutSpec | None = None
        self.current_view_idx: int = 0
        self.visited_counts = np.zeros(COMMIT_ACTION, dtype=np.int32)
        self.view_steps: int = 0
        self.last_est: dict = {}
        self.last_grasp: dict = {}
        self.last_frame = None
        self.prev_best_g: float = 0.0
        self.episode_shaping_total: float = 0.0

    def _move_to_q(self, q_target) -> bool:
        from mobile_manipulator.sim.commands import is_command_arrived, is_command_terminal_failure

        render = self.cfg.render_during_motion
        ticket = self.runtime.safety_ticket()
        cmd_id = self.runtime.submit_arm_target(
            list(q_target),
            speed=self.cfg.view_move_speed_rad_s,
            tolerance_rad=0.025,
            timeout_s=8.0,
            ticket=ticket,
        )
        max_steps = int(math.ceil(8.0 / self.runtime.dt)) + 30
        self.last_move_status = 'executing'
        for _ in range(max_steps):
            snap = self.runtime.step(render=render)
            if snap is None:
                self.last_move_status = 'runtime_stopped'
                return False
            if self.runtime.contact_safety.state != 'NORMAL':
                self.last_move_status = 'safety_stopped'
                return False
            try:
                res = (
                    self.runtime.safe_command_result(cmd_id)
                    if hasattr(self.runtime, 'safe_command_result')
                    else self.runtime.command_result(cmd_id)
                )
            except KeyError:
                self.last_move_status = 'missing_receipt'
                return False
            # 严格区分 target_generated 与 succeeded：绝不将 target_generated 误判为到位成功
            if is_command_arrived(res):
                # 到达后短暂沉降 6 步（0.05s）消除末端微振，期间同样监视 ContactSafety
                for _ in range(6):
                    if self.runtime.step(render=render) is None:
                        self.last_move_status = 'runtime_stopped'
                        return False
                    if self.runtime.contact_safety.state != 'NORMAL':
                        self.last_move_status = 'safety_stopped'
                        return False
                self.last_move_status = 'succeeded'
                return True
            failed, st = is_command_terminal_failure(res)
            if failed:
                self.last_move_status = st
                return False
            self.last_move_status = st
        if self.last_move_status == 'target_generated':
            self.last_move_status = 'target_generated_not_arrived'
        else:
            self.last_move_status = 'max_steps_timeout'
        return False

    def _move_to_view(self, view_idx: int) -> bool:
        q_target = VIEWPOINT_Q_RAD[view_idx]
        # 快速训练档跳过已验证无碰视点间的 200 步插值等待，但仍拍摄百分百真实的 Isaac Sim RGB-D
        if self.cfg.fast_view_snap and self.cfg.commit_mode == 'geometry_eval' and not self.cfg.render_during_motion:
            return self.runtime.snap_arm_q(q_target, settle_steps=4)
        q_now = self.runtime.actual_arm_q()
        # 左右跨侧切换（如 V1 <-> V2）经由高净空 V0 过渡，确保指尖全程远离 50cm 桌沿
        if view_idx != 0 and q_now[0] * q_target[0] < -0.5:
            if not self._move_to_q(VIEWPOINT_Q_RAD[0]):
                return False
        return self._move_to_q(q_target)

    def _observe_current_view(self, view_idx: int):
        frame = self.runtime.capture_rgbd()
        if frame is None:
            raise RuntimeError('Failed to capture RGB-D frame from SimulationRuntime')
        self.last_frame = frame
        self.last_est = self.estimator.update(frame, view_id=VIEWPOINT_NAMES[view_idx])
        self.last_grasp = self.grasp_eval.evaluate(
            self.last_est['target'],
            self.last_est['obstacle'],
            base_pose=self.current_layout.base_pose,
        )

    def _build_obs(self) -> np.ndarray:
        obs = np.zeros(31, dtype=np.float32)
        obs[self.current_view_idx] = 1.0
        obs[5:10] = np.clip(self.visited_counts / 2.0, 0.0, 1.0)
        obs[10] = max(0.0, 1.0 - self.view_steps / max(1, self.cfg.max_view_steps))

        lf = self.last_est.get('last_frame', {})
        obs[11] = min(1.0, lf.get('target_pixels', 0) / 4000.0)
        obs[12] = float(lf.get('target_valid_depth_ratio', 0.0))
        obs[13] = min(1.0, lf.get('obstacle_pixels', 0) / 8000.0)

        t = self.last_est.get('target', {})
        t_seen = bool(t.get('seen', False))
        obs[14] = 1.0 if t_seen else 0.0
        if t_seen and t.get('center_m') is not None:
            c = np.asarray(t['center_m'], dtype=float)
            obs[15] = np.clip((c[0] - 1.02) / 0.15, -2.0, 2.0)
            obs[16] = np.clip(c[1] / 0.20, -2.0, 2.0)
            obs[17] = np.clip((c[2] - 0.525) / 0.05, -2.0, 2.0)
            obs[18] = float(t.get('coverage', 0.0))
            obs[19] = float(np.clip(t.get('uncertainty_m', 0.08) / 0.08, 0.0, 1.0))
            obs[20] = min(1.0, t.get('voxel_count', 0) / 150.0)
        else:
            obs[19] = 1.0

        o = self.last_est.get('obstacle', {})
        o_seen = bool(o.get('seen', False))
        obs[21] = 1.0 if o_seen else 0.0
        if o_seen and o.get('center_m') is not None:
            oc = np.asarray(o['center_m'], dtype=float)
            obs[22] = np.clip((oc[0] - 0.95) / 0.15, -2.0, 2.0)
            obs[23] = np.clip(oc[1] / 0.25, -2.0, 2.0)
            ref_y = float(t['center_m'][1]) if (t_seen and t.get('center_m') is not None) else 0.0
            obs[24] = np.clip((oc[1] - ref_y) / 0.20, -2.0, 2.0)

        obs[25] = float(self.last_grasp.get('best_score', 0.0))
        obs[26] = float(self.last_grasp.get('feasible_ratio', 0.0))
        scores = self.last_grasp.get('per_candidate_scores', [0.0, 0.0, 0.0, 0.0])
        obs[27:31] = np.asarray(scores[:4], dtype=np.float32)
        return obs

    def _info(self, extra: dict | None = None) -> dict:
        t = self.last_est.get('target', {})
        true_t = self.runtime.scene.target.data.root_state_w[0, :3].detach().cpu().numpy()
        err_xy = (float(np.linalg.norm(np.asarray(t['center_m'])[:2] - true_t[:2]))
                  if (t.get('seen') and t.get('center_m') is not None) else None)
        info = dict(
            layout_class=self.current_layout.layout_class if self.current_layout else None,
            current_view=VIEWPOINT_NAMES[self.current_view_idx],
            view_steps=self.view_steps,
            best_graspability=float(self.last_grasp.get('best_score', 0.0)),
            target_seen=bool(t.get('seen', False)),
            target_coverage=float(t.get('coverage', 0.0)),
            target_center_error_xy_m=err_xy,
            commit_mode=self.cfg.commit_mode,
        )
        if extra:
            info.update(extra)
        return info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if options and 'layout' in options:
            layout = options['layout']
        elif self.fixed_layouts is not None:
            layout = self.fixed_layouts[self._fixed_idx % len(self.fixed_layouts)]
            self._fixed_idx += 1
        else:
            cls = options.get('layout_class') if options else None
            layout = sample_layout(self.rng, cls, table_height=self.runtime.scene.cfg.table_height)
        self.current_layout = layout

        self.runtime.reset(
            base_pose=layout.base_pose,
            target_pose=layout.target_pos,
            occluder_pose=layout.occluder_pos,
        )
        # 无渲染快速沉降到位
        while not self.runtime.ready:
            if self.runtime.step(render=self.cfg.render_during_motion) is None:
                raise RuntimeError('Simulation stopped during reset settling')

        self.estimator.reset(self.runtime.contact_safety.generation)
        self.current_view_idx = 0
        self.visited_counts[:] = 0
        self.view_steps = 0
        self.episode_shaping_total = 0.0

        # 移动到初始中心视点 V0 并采集首帧
        ok = self._move_to_view(0)
        if not ok:
            raise RuntimeError('Failed to move to initial viewpoint V0_center')
        self.visited_counts[0] = 1
        self._observe_current_view(0)
        self.prev_best_g = float(self.last_grasp.get('best_score', 0.0))

        return self._build_obs(), self._info()

    def step(self, action: int):
        action = int(action)
        terminated = False
        truncated = False
        reward = 0.0
        extra = {}

        if action == COMMIT_ACTION:
            best_cand = self.last_grasp.get('best')
            # 在机械臂接触物体前记录真实的视觉估计误差
            t_est = self.last_est.get('target', {})
            true_t_before = self.runtime.scene.target.data.root_state_w[0, :3].detach().cpu().numpy().copy()
            pre_err_xy = (float(np.linalg.norm(np.asarray(t_est['center_m'])[:2] - true_t_before[:2]))
                          if (t_est.get('seen') and t_est.get('center_m') is not None) else None)
            if self.cfg.commit_mode == 'geometry_eval':
                true_o = (self.runtime.scene.occluder.data.root_state_w[0, :3].detach().cpu().numpy()
                          if self.runtime.scene.occluder is not None else None)
                true_o_size = (np.asarray(self.runtime.scene.cfg.occluder.size, dtype=float)
                               if self.runtime.scene.cfg.occluder is not None else None)
                outcome = evaluate_geometry_proxy_commit(
                    best_cand,
                    true_target_pos=true_t_before,
                    true_obstacle_pos=true_o,
                    true_obstacle_size=true_o_size,
                    evaluator=self.grasp_eval,
                )
            elif self.cfg.commit_mode == 'full_physics':
                outcome = execute_physics_grasp_commit(
                    self.runtime,
                    best_cand,
                    render=self.cfg.render_during_motion,
                )
            else:
                raise ValueError(f'Unknown commit_mode: {self.cfg.commit_mode}')

            if outcome['success']:
                reward = self.cfg.success_reward
            elif outcome['collision']:
                reward = self.cfg.collision_penalty
            else:
                reward = self.cfg.miss_penalty
            terminated = True
            extra.update(outcome=outcome, committed=True, success=bool(outcome['success']),
                         collision=bool(outcome['collision']), target_center_error_xy_m=pre_err_xy)
            return self._build_obs(), float(reward), terminated, truncated, self._info(extra)

        # 观察动作 0..4
        revisit = self.visited_counts[action] > 0
        reward += self.cfg.view_step_cost + (self.cfg.revisit_penalty if revisit else 0.0)
        self.view_steps += 1

        if action != self.current_view_idx:
            ok = self._move_to_view(action)
            if not ok:
                reward += self.cfg.collision_penalty
                terminated = True
                extra.update(committed=False, success=False, collision=True,
                             outcome=dict(success=False, collision=True, reason='view_move_failed'))
                return self._build_obs(), float(reward), terminated, truncated, self._info(extra)
            self.current_view_idx = action

        self.visited_counts[action] += 1
        self._observe_current_view(action)

        # 有界可抓取性增量辅助奖励（整回合封顶 [-0.5, +0.5]，绝不压过真实抓取终局奖励）
        new_g = float(self.last_grasp.get('best_score', 0.0))
        if self.cfg.graspability_shaping_weight > 0.0:
            raw_delta = self.cfg.graspability_shaping_weight * (new_g - self.prev_best_g)
            clipped_total = float(np.clip(self.episode_shaping_total + raw_delta, -0.5, 0.5))
            reward += clipped_total - self.episode_shaping_total
            self.episode_shaping_total = clipped_total
        self.prev_best_g = new_g

        if self.view_steps >= self.cfg.max_view_steps:
            reward += self.cfg.budget_exhaust_penalty
            terminated = True
            extra.update(committed=False, success=False, collision=False,
                         outcome=dict(success=False, collision=False, reason='view_budget_exhausted'))

        return self._build_obs(), float(reward), terminated, truncated, self._info(extra)
