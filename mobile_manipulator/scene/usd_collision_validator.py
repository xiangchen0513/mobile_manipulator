"""独立 15 轴 OBB SAT 碰撞校验器与场景碰撞体构造工具（原 tasks/grasp_executor_6dof.py 主实现）。

完全独立于 tasks 执行循环与具体规划器：同时作为自研 GraspPlanner6D 与 cuRobo CuRoboGraspPlanner 的
统一独立碰撞审计后端（全臂 + 厚指 + 闭合扫掠 + 被抓物体扫掠）。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.contracts.grasp_types import HeldObjectSpec, ValidationResult
from mobile_manipulator.contracts.gripper_geometry import (
    OFFLINE_USD_COLLIDERS_PATH,
    PARALLEL_FINGER_CENTER_Z_M,
    PARALLEL_FINGER_CLOSED_OFFSET_Y_M,
    PARALLEL_FINGER_MIN_GAP_M,
    PARALLEL_FINGER_Q_MAX_M,
)
from mobile_manipulator.contracts.math_utils import _rodrigues_3x3
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.scene.collision_geometry import (
    UrdfBodyPoses,
    collect_collision_geometry,
    pose_matrix,
    world_box,
)


def build_static_fixture_shapes(scene_cfg) -> list[dict]:
    """仅根据已知静态固定环境结构（桌板/桌腿/临时顶板 或 一体化货架全部静态部件）构造碰撞 OBB 表。

    严格不含任何动态目标物体（Obj_*）或障碍物（Obs_*），用于 M2B+ 在线规划的零真值泄漏隔离。
    """
    shapes: list[dict] = []

    def _add_static_box(path: str, size: tuple[float, float, float], center: tuple[float, float, float]):
        hx, hy, hz = 0.5 * size[0], 0.5 * size[1], 0.5 * size[2]
        cx, cy, cz = center
        shapes.append(dict(
            path=path,
            type='Cube',
            enabled=True,
            body=None,
            body_path=None,
            group=None,
            local_min=[cx - hx, cy - hy, cz - hz],
            local_max=[cx + hx, cy + hy, cz + hz],
            bounds_frame='world',
        ))

    if hasattr(scene_cfg, 'static_box_specs'):
        for prim_path, size_xyz, center_xyz in scene_cfg.static_box_specs():
            _add_static_box(f'{prim_path}/geometry/mesh', size_xyz, center_xyz)
        return shapes

    _add_static_box(
        f'{scene_cfg.table_path}/Top/geometry/mesh',
        (scene_cfg.table_depth, scene_cfg.table_width, scene_cfg.tabletop_thickness),
        scene_cfg.table_center,
    )
    leg_height = scene_cfg.table_height - scene_cfg.tabletop_thickness
    offset = scene_cfg.leg_inset + scene_cfg.leg_width / 2.0
    for i, x in enumerate((
        scene_cfg.table_front_edge_x + offset,
        scene_cfg.table_front_edge_x + scene_cfg.table_depth - offset,
    )):
        for j, y in enumerate((
            scene_cfg.table_center_y - scene_cfg.table_width / 2.0 + offset,
            scene_cfg.table_center_y + scene_cfg.table_width / 2.0 - offset,
        )):
            _add_static_box(
                f'{scene_cfg.table_path}/Leg_{i}_{j}/geometry/mesh',
                (scene_cfg.leg_width, scene_cfg.leg_width, leg_height),
                (x, y, leg_height / 2.0),
            )
    if getattr(scene_cfg, 'shelf_clearance_m', None) is not None:
        shelf_z = scene_cfg.table_height + scene_cfg.shelf_clearance_m + scene_cfg.shelf_thickness_m / 2.0
        _add_static_box(
            '/World/Scene/ShelfTop/geometry/mesh',
            (scene_cfg.table_depth, scene_cfg.table_width, scene_cfg.shelf_thickness_m),
            (scene_cfg.table_center[0], scene_cfg.table_center_y, shelf_z),
        )
    return shapes


def build_observed_box_shape(
    name: str,
    world_min: tuple[float, float, float] | np.ndarray,
    world_max: tuple[float, float, float] | np.ndarray,
) -> dict:
    """将在线感知观测到的非目标障碍点云包围盒包装为校验器形状（世界坐标，无真值 USD 路径）。"""
    lo = [float(v) for v in world_min]
    hi = [float(v) for v in world_max]
    return dict(
        path=f'/Observed/Obstacle_{name}',
        type='Cube',
        enabled=True,
        body=None,
        body_path=None,
        group=None,
        local_min=lo,
        local_max=hi,
        bounds_frame='world',
    )


def build_scene_collision_shapes(scene_cfg) -> list[dict]:
    """根据 MultiObjectTableSceneCfg 构造完整场景（静态结构 + 动态刚体真值尺寸）碰撞 OBB 表（仅用于离线诊断/真值复核）。"""
    shapes = build_static_fixture_shapes(scene_cfg)
    for spec in scene_cfg.objects:
        prim_name = spec.prim_path.rsplit('/', 1)[-1]
        if spec.shape == 'cuboid':
            hx, hy, hz = 0.5 * spec.size[0], 0.5 * spec.size[1], 0.5 * spec.size[2]
        elif spec.shape == 'cylinder':
            r_ext = spec.radius / math.cos(math.pi / 32.0)
            hx, hy, hz = r_ext, r_ext, 0.5 * spec.size[2]
        else:
            raise ValueError(f'Unsupported shape {spec.shape!r}')
        shapes.append(dict(
            path=f'{spec.prim_path}/geometry/mesh',
            type='Cube' if spec.shape == 'cuboid' else 'Cylinder',
            enabled=True,
            body=prim_name,
            body_path=spec.prim_path,
            group=None,
            local_min=[-hx, -hy, -hz],
            local_max=[hx, hy, hz],
            bounds_frame='rigid_body',
        ))
    return shapes


def make_held_object_spec(
    object_spec,
    T_world_link6_at_grasp: np.ndarray,
    T_world_obj_at_grasp: np.ndarray,
) -> HeldObjectSpec:
    """构造被抓物体相对 xarm_link6 的刚体扫掠 OBB（供货架微抬与水平抽出路径碰撞检查）。"""
    if object_spec.shape == 'cuboid':
        hx, hy, hz = 0.5 * object_spec.size[0], 0.5 * object_spec.size[1], 0.5 * object_spec.size[2]
    elif object_spec.shape == 'cylinder':
        r_ext = object_spec.radius / math.cos(math.pi / 32.0)
        hx, hy, hz = r_ext, r_ext, 0.5 * object_spec.size[2]
    else:
        raise ValueError(f'Unsupported shape {object_spec.shape!r}')
    T_link6_obj = np.linalg.inv(T_world_link6_at_grasp) @ T_world_obj_at_grasp
    return HeldObjectSpec(
        name=object_spec.name,
        local_min=(-hx, -hy, -hz),
        local_max=(hx, hy, hz),
        T_link6_obj=T_link6_obj,
    )


def _fast_box_separation(first, second) -> float:
    """与 collision_geometry.box_separation 数学严格等价（1e-15 精度）的零分配 15 轴 OBB SAT 距离下界。"""
    c1, r1, h1 = first
    c2, r2, h2 = second
    dx = float(c2[0] - c1[0])
    dy = float(c2[1] - c1[1])
    dz = float(c2[2] - c1[2])

    t0 = float(r1[0, 0]) * dx + float(r1[1, 0]) * dy + float(r1[2, 0]) * dz
    t1 = float(r1[0, 1]) * dx + float(r1[1, 1]) * dy + float(r1[2, 1]) * dz
    t2 = float(r1[0, 2]) * dx + float(r1[1, 2]) * dy + float(r1[2, 2]) * dz

    h10, h11, h12 = float(h1[0]), float(h1[1]), float(h1[2])
    h20, h21, h22 = float(h2[0]), float(h2[1]), float(h2[2])

    R = r1.T @ r2
    r00, r01, r02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
    r10, r11, r12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
    r20, r21, r22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
    a00, a01, a02 = abs(r00), abs(r01), abs(r02)
    a10, a11, a12 = abs(r10), abs(r11), abs(r12)
    a20, a21, a22 = abs(r20), abs(r21), abs(r22)

    best = abs(t0) - h10 - (a00 * h20 + a01 * h21 + a02 * h22)
    g = abs(t1) - h11 - (a10 * h20 + a11 * h21 + a12 * h22)
    if g > best: best = g
    g = abs(t2) - h12 - (a20 * h20 + a21 * h21 + a22 * h22)
    if g > best: best = g

    g = abs(t0 * r00 + t1 * r10 + t2 * r20) - h20 - (a00 * h10 + a10 * h11 + a20 * h12)
    if g > best: best = g
    g = abs(t0 * r01 + t1 * r11 + t2 * r21) - h21 - (a01 * h10 + a11 * h11 + a21 * h12)
    if g > best: best = g
    g = abs(t0 * r02 + t1 * r12 + t2 * r22) - h22 - (a02 * h10 + a12 * h11 + a22 * h12)
    if g > best: best = g

    n = math.hypot(r20, r10)
    if n > 1e-10:
        g = (abs(t2 * r10 - t1 * r20) - (h11 * a20 + h12 * a10) - (h21 * a02 + h22 * a01)) / n
        if g > best: best = g
    n = math.hypot(r21, r11)
    if n > 1e-10:
        g = (abs(t2 * r11 - t1 * r21) - (h11 * a21 + h12 * a11) - (h20 * a02 + h22 * a00)) / n
        if g > best: best = g
    n = math.hypot(r22, r12)
    if n > 1e-10:
        g = (abs(t2 * r12 - t1 * r22) - (h11 * a22 + h12 * a12) - (h20 * a01 + h21 * a00)) / n
        if g > best: best = g

    n = math.hypot(r20, r00)
    if n > 1e-10:
        g = (abs(t0 * r20 - t2 * r00) - (h10 * a20 + h12 * a00) - (h21 * a12 + h22 * a11)) / n
        if g > best: best = g
    n = math.hypot(r21, r01)
    if n > 1e-10:
        g = (abs(t0 * r21 - t2 * r01) - (h10 * a21 + h12 * a01) - (h20 * a12 + h22 * a10)) / n
        if g > best: best = g
    n = math.hypot(r22, r02)
    if n > 1e-10:
        g = (abs(t0 * r22 - t2 * r02) - (h10 * a22 + h12 * a02) - (h20 * a11 + h21 * a10)) / n
        if g > best: best = g

    n = math.hypot(r10, r00)
    if n > 1e-10:
        g = (abs(t1 * r00 - t0 * r10) - (h10 * a10 + h11 * a00) - (h21 * a22 + h22 * a21)) / n
        if g > best: best = g
    n = math.hypot(r11, r01)
    if n > 1e-10:
        g = (abs(t1 * r01 - t0 * r11) - (h10 * a11 + h11 * a01) - (h20 * a22 + h22 * a20)) / n
        if g > best: best = g
    n = math.hypot(r12, r02)
    if n > 1e-10:
        g = (abs(t1 * r02 - t0 * r12) - (h10 * a12 + h11 * a02) - (h20 * a21 + h21 * a20)) / n
        if g > best: best = g
    return best


fast_box_separation = _fast_box_separation


class UsdCollisionValidator:
    """基于真实 USD 碰撞几何（collect_collision_geometry）与 UrdfBodyPoses 的全臂+双指+被抓物路径碰撞校验器。"""

    def __init__(self, runtime=None, urdf_path=KINEMATICS_URDF, *, _robot_shapes=None, _scene_shapes=None, _finger_offsets_open=None, _default_joints=None):
        self.fk = UrdfBodyPoses(urdf_path)
        self.arm_joint_names = ARM_CONTROL_CFG.joint_names
        self._arm_joint_idx = {name: i for i, name in enumerate(self.arm_joint_names)}
        self._q_home_nominal = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)

        if runtime is not None:
            rows = [s for s in collect_collision_geometry(runtime.sim.stage) if s['enabled'] and 'local_min' in s]
            self.robot_shapes = [s for s in rows if s['path'].startswith('/World/Robot/')]
            self.scene_shapes = [s for s in rows if s['path'].startswith('/World/Scene/')]

            states = runtime.robot.data.body_state_w[0].detach().cpu().numpy()
            actual = {name: pose_matrix(s[:3], s[3:7]) for name, s in zip(runtime.robot.body_names, states)}
            self.finger_offsets_open = {
                n: np.linalg.inv(actual['xarm_link6']) @ actual[n]
                for n in ('xarm_left_finger', 'xarm_right_finger')
                if n in actual and 'xarm_link6' in actual
            }
            self.default_joints = dict(zip(runtime.robot.joint_names, runtime.robot.data.joint_pos[0].cpu().tolist()))
        else:
            self.robot_shapes = list(_robot_shapes or ())
            self.scene_shapes = list(_scene_shapes or ())
            self.finger_offsets_open = {k: np.asarray(v, dtype=np.float64) for k, v in (_finger_offsets_open or {}).items()}
            self.default_joints = dict(_default_joints or {})

        needed_bodies = {'base_footprint', 'xarm_link1', 'xarm_link2', 'xarm_link3', 'xarm_link4', 'xarm_link5', 'xarm_link6'}
        parent_of = {child: parent for parent, child, *_ in self.fk.joints}
        ancestors = set(needed_bodies)
        for b in list(needed_bodies):
            cur = b
            while cur in parent_of:
                cur = parent_of[cur]
                ancestors.add(cur)
        resolved = {'base_footprint'}
        rem = [j for j in self.fk.joints if j[1] in ancestors]
        self._fast_joints = []
        while rem:
            nxt = []
            for parent, child, name, kind, xyz, rpy, axis in rem:
                if parent not in resolved:
                    nxt.append((parent, child, name, kind, xyz, rpy, axis))
                    continue
                R_fix = Rotation.from_euler('xyz', rpy).as_matrix().astype(np.float64)
                ax = np.asarray(axis, dtype=np.float64)
                ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
                arm_idx = self._arm_joint_idx.get(name, -1)
                default_q = float(self.default_joints.get(name, 0.0))
                if kind == 'fixed' or (arm_idx < 0 and abs(default_q) < 1e-12):
                    T_fix = np.eye(4, dtype=np.float64)
                    T_fix[:3, :3] = R_fix
                    T_fix[:3, 3] = xyz
                    self._fast_joints.append((parent, child, -1, T_fix, None, None))
                else:
                    if arm_idx < 0:
                        T_fix = np.eye(4, dtype=np.float64)
                        T_fix[:3, :3] = R_fix @ _rodrigues_3x3(ax, default_q)
                        T_fix[:3, 3] = xyz
                        self._fast_joints.append((parent, child, -1, T_fix, None, None))
                    else:
                        self._fast_joints.append((parent, child, arm_idx, np.asarray(xyz, dtype=np.float64), R_fix, ax))
                resolved.add(child)
            if len(nxt) == len(rem):
                break
            rem = nxt

        self._robot_meta = []
        for s in self.robot_shapes:
            lo = np.asarray(s['local_min'], dtype=np.float64)
            hi = np.asarray(s['local_max'], dtype=np.float64)
            c = 0.5 * (lo + hi)
            h = 0.5 * (hi - lo)
            self._robot_meta.append((s['path'], s.get('body'), s.get('group'), c, h, float(np.linalg.norm(h))))

    @classmethod
    def from_offline_cache(
        cls,
        scene_shapes: list[dict],
        *,
        cache_path: Path = OFFLINE_USD_COLLIDERS_PATH,
        urdf_path=KINEMATICS_URDF,
    ) -> 'UsdCollisionValidator':
        """纯 CPU 离线构造真实 USD 校验器（无需启动 Isaac Sim，直接加载从 parallel_gripper.usda 提取的精确 OBB）。"""
        data = json.loads(Path(cache_path).read_text())
        fingers = {k: np.asarray(v, dtype=np.float64) for k, v in data['authored_finger_offsets_open'].items()}
        default_joints = {name: 0.0 for name in ARM_CONTROL_CFG.joint_names}
        return cls(
            runtime=None,
            urdf_path=urdf_path,
            _robot_shapes=data['robot_shapes'],
            _scene_shapes=scene_shapes,
            _finger_offsets_open=fingers,
            _default_joints=default_joints,
        )

    @classmethod
    def from_observed_scene(
        cls,
        static_fixture_shapes: list[dict],
        observed_obstacle_shapes: list[dict] | tuple[dict, ...] = (),
        *,
        cache_path: Path = OFFLINE_USD_COLLIDERS_PATH,
        urdf_path=KINEMATICS_URDF,
    ) -> 'UsdCollisionValidator':
        """M2B+ 在线零真值泄漏校验器：仅使用机器人离线碰撞缓存 + 已知静态固定结构 + 观测重建障碍几何。"""
        combined = [*static_fixture_shapes, *observed_obstacle_shapes]
        for s in combined:
            p = str(s.get('path', ''))
            if p.startswith('/World/Scene/Obj_') or p.startswith('/World/Scene/Obs_'):
                raise ValueError(f'Dynamic ground-truth USD shape forbidden in online validator: {p}')
        return cls.from_offline_cache(combined, cache_path=cache_path, urdf_path=urdf_path)

    def has_dynamic_scene_gt_shapes(self) -> bool:
        """检查 scene_shapes 是否包含动态物体/障碍物真值 USD 几何，用于在线规划防泄漏断言。"""
        return any(
            str(s.get('path', '')).startswith(('/World/Scene/Obj_', '/World/Scene/Obs_'))
            for s in self.scene_shapes
        )

    def _finger_offsets(self, finger_gap_m: float | None = None) -> dict[str, np.ndarray]:
        """根据期望夹爪开口（None=全张开 88mm；数值=夹持宽度）计算左右指相对 xarm_link6 的精确刚体变换。"""
        if finger_gap_m is None:
            return self.finger_offsets_open
        q_prismatic = float(np.clip(0.5 * (float(finger_gap_m) - PARALLEL_FINGER_MIN_GAP_M), 0.0, PARALLEL_FINGER_Q_MAX_M))
        y_off = PARALLEL_FINGER_CLOSED_OFFSET_Y_M + q_prismatic
        out = {}
        for name, base_mat in self.finger_offsets_open.items():
            m = np.asarray(base_mat, dtype=np.float64).copy()
            m[1, 3] = y_off if 'left' in name else -y_off
            out[name] = m
        return out

    def _robot_body_poses(
        self,
        base_pose: tuple[float, float, float],
        q_arm: np.ndarray,
        *,
        finger_gap_m: float | None = None,
    ) -> dict[str, np.ndarray]:
        bx, by, byaw = base_pose
        cy, sy = math.cos(float(byaw)), math.sin(float(byaw))
        T_root = np.array([
            [cy, -sy, 0.0, float(bx)],
            [sy,  cy, 0.0, float(by)],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        poses = {'base_footprint': T_root}
        for parent, child, arm_idx, t_or_xyz, R_fix, ax in self._fast_joints:
            Tp = poses[parent]
            if arm_idx < 0:
                poses[child] = Tp @ t_or_xyz
            else:
                R_loc = R_fix @ _rodrigues_3x3(ax, float(q_arm[arm_idx]))
                Tc = np.empty((4, 4), dtype=np.float64)
                Tc[:3, :3] = Tp[:3, :3] @ R_loc
                Tc[:3, 3] = Tp[:3, :3] @ t_or_xyz + Tp[:3, 3]
                Tc[3, :] = (0.0, 0.0, 0.0, 1.0)
                poses[child] = Tc
        T6 = poses['xarm_link6']
        for name, offset in self._finger_offsets(finger_gap_m).items():
            poses[name] = T6 @ offset
        return poses

    def link6_world_pose(self, base_pose: tuple[float, float, float], q_arm: np.ndarray) -> np.ndarray:
        return self._robot_body_poses(base_pose, q_arm)['xarm_link6']

    def check_path(
        self,
        q_start: np.ndarray,
        q_end: np.ndarray,
        base_pose: tuple[float, float, float],
        scene_body_poses: dict[str, np.ndarray],
        *,
        exclude_scene_prefixes: tuple[str, ...] = (),
        stage: str = 'path',
        max_step_rad: float = 0.04,
        external_clearance_m: float = 0.005,
        self_clearance_m: float = 0.003,
        check_groups: tuple[str, ...] = ('arm', 'gripper'),
        finger_gap_m: float | None = None,
        held_object: HeldObjectSpec | None = None,
        held_allow_start_support_contact: bool = False,
        support_prefix: str | tuple[str, ...] = ('/World/Scene/Table/Top', '/World/Scene/Shelf/Floor'),
    ) -> ValidationResult:
        """沿关节线性插值路径校验真实 USD OBB 外部净空、非相邻连杆自碰撞及可选被抓物体扫掠碰撞。"""
        start = np.asarray(q_start, dtype=np.float64)
        end = np.asarray(q_end, dtype=np.float64)
        span = float(np.max(np.abs(end - start)))
        n_samples = max(2, int(math.ceil(span / max_step_rad)) + 1)

        scene_check = [
            s for s in self.scene_shapes
            if not any(s['path'].startswith(pref) for pref in exclude_scene_prefixes)
        ]
        scene_boxes = []
        for s in scene_check:
            wb = world_box(s, scene_body_poses)
            scene_boxes.append((s['path'], wb, float(np.linalg.norm(wb[2]))))

        held_lo = np.asarray(held_object.local_min, dtype=np.float64) if held_object is not None else None
        held_hi = np.asarray(held_object.local_max, dtype=np.float64) if held_object is not None else None
        held_center_local = 0.5 * (held_lo + held_hi) if held_object is not None else None
        held_half_local = 0.5 * (held_hi - held_lo) if held_object is not None else None
        held_rad = float(np.linalg.norm(held_half_local)) if held_object is not None else 0.0
        held_path = f'/HeldObject/{held_object.name}' if held_object is not None else ''

        min_ext = float('inf')
        min_self = float('inf')
        ext_pair = None
        self_pair = None
        self_violated = False
        violated_self_gap = float('inf')
        violated_self_pair = None
        is_near_home_start = float(np.max(np.abs(start - self._q_home_nominal))) < 0.08
        is_near_home_end = float(np.max(np.abs(end - self._q_home_nominal))) < 0.08
        chk_grp_set = set(check_groups)

        for sample_i, q in enumerate(np.linspace(start, end, n_samples)):
            poses = self._robot_body_poses(base_pose, q, finger_gap_m=finger_gap_m)
            all_r_boxes = []
            for path_r, body_r, grp_r, c_loc, h_loc, rad_r in self._robot_meta:
                mat = poses[body_r]
                wb = (mat[:3, :3] @ c_loc + mat[:3, 3], mat[:3, :3], h_loc)
                all_r_boxes.append((path_r, body_r, grp_r, wb, rad_r))

            for path_a, _, grp_a, box_a, rad_a in all_r_boxes:
                if grp_a not in chk_grp_set:
                    continue
                ca = box_a[0]
                for path_b, box_b, rad_b in scene_boxes:
                    if math.isfinite(min_ext):
                        d = box_b[0] - ca
                        if math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])) - rad_a - rad_b >= min_ext:
                            continue
                    gap = _fast_box_separation(box_a, box_b)
                    if gap < min_ext:
                        min_ext = gap
                        ext_pair = (path_a, path_b)

            if held_object is not None:
                T_obj_w = poses['xarm_link6'] @ held_object.T_link6_obj
                c_obj = T_obj_w[:3, :3] @ held_center_local + T_obj_w[:3, 3]
                box_obj = (c_obj, T_obj_w[:3, :3], held_half_local)
                support_prefixes = (support_prefix,) if isinstance(support_prefix, str) else tuple(support_prefix)
                for path_b, box_b, rad_b in scene_boxes:
                    if held_allow_start_support_contact and any(path_b.startswith(sp) for sp in support_prefixes) and sample_i < n_samples - 1:
                        continue
                    if math.isfinite(min_ext):
                        d = box_b[0] - c_obj
                        if math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])) - held_rad - rad_b >= min_ext:
                            continue
                    gap = _fast_box_separation(box_obj, box_b)
                    if gap < min_ext:
                        min_ext = gap
                        ext_pair = (held_path, path_b)

            for path_a, body_a, _, box_a, rad_a in all_r_boxes:
                is_tool = body_a in ('xarm_link6', 'xarm_left_finger', 'xarm_right_finger')
                is_mid = body_a in ('xarm_link3', 'xarm_link4', 'xarm_link5')
                if not (is_tool or is_mid):
                    continue
                ca = box_a[0]
                for path_b, body_b, _, box_b, rad_b in all_r_boxes:
                    check_pair = (
                        (is_tool and body_b in ('base_footprint', 'xarm_link1', 'xarm_link2', 'xarm_link3'))
                        or (is_mid and body_b == 'base_footprint')
                    )
                    if not check_pair:
                        continue
                    is_at_home_endpoint = (
                        (sample_i == 0 and is_near_home_start)
                        or (sample_i >= n_samples - 2 and is_near_home_end and float(np.max(np.abs(q - self._q_home_nominal))) < 0.08)
                    )
                    is_known_home_concavity = (
                        is_at_home_endpoint
                        and body_a in ('xarm_left_finger', 'xarm_right_finger')
                        and path_b == '/World/Robot/base_footprint/collisions'
                    )
                    pair_req = -0.005 if is_known_home_concavity else (0.0 if sample_i == 0 else self_clearance_m)
                    d = box_b[0] - ca
                    sphere_lb = math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])) - rad_a - rad_b
                    if sphere_lb >= pair_req and (not math.isfinite(min_self) or sphere_lb >= min_self):
                        if math.isfinite(min_self):
                            continue
                    gap = _fast_box_separation(box_a, box_b)
                    if not is_known_home_concavity or gap < pair_req:
                        if gap < min_self:
                            min_self = gap
                            self_pair = (path_a, path_b)
                    violated_now = (gap <= pair_req) if sample_i == 0 and not is_known_home_concavity else (gap < pair_req)
                    if violated_now:
                        self_violated = True
                        if gap < violated_self_gap:
                            violated_self_gap = gap
                            violated_self_pair = (path_a, path_b)

        ok_ext = (min_ext >= external_clearance_m) if math.isfinite(min_ext) else True
        ok_self = not self_violated
        if self_violated and violated_self_gap < min_self:
            min_self = violated_self_gap
            self_pair = violated_self_pair
        valid = bool(ok_ext and ok_self)
        if not ok_ext:
            reason = f'{stage}_external_collision_risk({min_ext*1000:.1f}mm:{ext_pair})'
        elif not ok_self:
            reason = f'{stage}_self_collision_risk({violated_self_gap*1000:.1f}mm:{violated_self_pair})'
        else:
            reason = 'ok'

        return ValidationResult(
            valid=valid,
            min_external_clearance_m=float(min_ext) if math.isfinite(min_ext) else 10.0,
            min_self_clearance_m=float(min_self) if math.isfinite(min_self) else 10.0,
            closest_external_pair=ext_pair,
            closest_self_pair=self_pair,
            samples_checked=n_samples,
            stage=stage,
            reason=reason,
        )

    def check_waypoint_path(
        self,
        waypoints: list[np.ndarray] | tuple[np.ndarray, ...],
        base_pose: tuple[float, float, float],
        scene_body_poses: dict[str, np.ndarray],
        *,
        exclude_scene_prefixes: tuple[str, ...] = (),
        stage: str = 'waypoints',
        max_step_rad: float = 0.04,
        external_clearance_m: float = 0.003,
        self_clearance_m: float = 0.003,
        finger_gap_m: float | None = None,
        held_object: HeldObjectSpec | None = None,
        allow_first_segment_support_contact: bool = False,
        early_exit: bool = False,
    ) -> ValidationResult:
        """分段校验多航点连续轨迹（如货架微抬 -> 多步水平抽出 -> 货架外抬升），汇总最小净空与首个失败原因。"""
        if len(waypoints) < 2:
            return ValidationResult(True, 10.0, 10.0, None, None, 0, stage, 'ok')
        min_ext = float('inf')
        min_self = float('inf')
        ext_pair = None
        self_pair = None
        total_samples = 0
        first_fail_reason = ''
        all_ok = True
        for seg_i in range(len(waypoints) - 1):
            v = self.check_path(
                waypoints[seg_i], waypoints[seg_i + 1], base_pose, scene_body_poses,
                exclude_scene_prefixes=exclude_scene_prefixes,
                stage=f'{stage}_seg{seg_i}',
                max_step_rad=max_step_rad,
                external_clearance_m=external_clearance_m,
                self_clearance_m=self_clearance_m,
                finger_gap_m=finger_gap_m,
                held_object=held_object,
                held_allow_start_support_contact=(allow_first_segment_support_contact and seg_i == 0),
            )
            total_samples += v.samples_checked
            if v.min_external_clearance_m < min_ext:
                min_ext = v.min_external_clearance_m
                ext_pair = v.closest_external_pair
            if v.min_self_clearance_m < min_self:
                min_self = v.min_self_clearance_m
                self_pair = v.closest_self_pair
            if not v.valid:
                all_ok = False
                if not first_fail_reason:
                    first_fail_reason = v.reason
                if early_exit:
                    break
        return ValidationResult(
            valid=all_ok,
            min_external_clearance_m=float(min_ext) if math.isfinite(min_ext) else 10.0,
            min_self_clearance_m=float(min_self) if math.isfinite(min_self) else 10.0,
            closest_external_pair=ext_pair,
            closest_self_pair=self_pair,
            samples_checked=total_samples,
            stage=stage,
            reason='ok' if all_ok else first_fail_reason,
        )

    def check_gripper_closing_sweep(
        self,
        q_grasp: np.ndarray,
        base_pose: tuple[float, float, float],
        scene_body_poses: dict[str, np.ndarray],
        *,
        pregrasp_opening_m: float,
        exclude_scene_prefixes: tuple[str, ...] = (),
        external_clearance_m: float = 0.003,
        stage: str = 'closing_sweep',
    ) -> ValidationResult:
        """在闭合位姿 q_grasp 校验平行夹爪闭合扫掠包络（双指外包络 + 两指间闭合腔体）相对非目标邻物/静态结构的净空。"""
        poses = self._robot_body_poses(base_pose, np.asarray(q_grasp, dtype=np.float64), finger_gap_m=pregrasp_opening_m)
        T6 = poses['xarm_link6']
        R6 = T6[:3, :3]
        p6 = T6[:3, 3]

        finger_half_x = 0.01600000
        finger_thick_y = 2.0 * 0.01596467
        finger_half_z = 0.03346467
        sweep_half_y = 0.5 * float(pregrasp_opening_m) + finger_thick_y
        sweep_c_loc = np.array([0.0, 0.0, PARALLEL_FINGER_CENTER_Z_M], dtype=np.float64)
        sweep_h = np.array([finger_half_x, sweep_half_y, finger_half_z], dtype=np.float64)
        sweep_box = (p6 + R6 @ sweep_c_loc, R6, sweep_h)
        sweep_rad = float(np.linalg.norm(sweep_h))

        scene_check = [
            s for s in self.scene_shapes
            if not any(s['path'].startswith(pref) for pref in exclude_scene_prefixes)
        ]
        min_ext = float('inf')
        ext_pair = None
        for s in scene_check:
            wb = world_box(s, scene_body_poses)
            d = wb[0] - sweep_box[0]
            if math.isfinite(min_ext):
                if math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])) - sweep_rad - float(np.linalg.norm(wb[2])) >= min_ext:
                    continue
            gap = _fast_box_separation(sweep_box, wb)
            if gap < min_ext:
                min_ext = gap
                ext_pair = ('/World/Robot/xarm_gripper/closing_sweep', s['path'])

        ok_ext = (min_ext >= external_clearance_m) if math.isfinite(min_ext) else True
        reason = 'ok' if ok_ext else f'{stage}_neighbor_pinch_risk({min_ext*1000:.1f}mm:{ext_pair})'
        return ValidationResult(
            valid=bool(ok_ext),
            min_external_clearance_m=float(min_ext) if math.isfinite(min_ext) else 10.0,
            min_self_clearance_m=10.0,
            closest_external_pair=ext_pair,
            closest_self_pair=None,
            samples_checked=1,
            stage=stage,
            reason=reason,
        )
