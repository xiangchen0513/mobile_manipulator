"""xArm6 + 冻结平行夹爪 + 腕部 D435 支架的 cuRobo v2 模型构造与一致性核验工具。

设计原则：
1. 单一几何真源：
   - 运动学链（base_footprint -> base_link -> xarm_link_base -> xarm_link1..6）直接从
     `description/runtime/kinematics_v02.urdf` 程序化提取（不修改冻结 URDF）；
   - 碰撞几何直接从 `mobile_manipulator/assets/parallel_gripper_usd_colliders.json` 读取
     各连杆真实 USD OBB（含底盘/轮子/MID360、link1..5、含 D435 支架的 link6、平行双指），
     采用精确面贴合内接球网格填充，不靠放大/关闭碰撞换取通过；
2. 严格区分安全限位与诊断限位：
   - 默认运行模式 `limit_mode='comfort'` 严格锁死在 `XARM6_COMFORT_LIMITS_DEG`
     （与 `FastConstrainedIK`、`ComfortRM4D` 完全一致）；
   - `limit_mode='raw_hw_offline_diag_only'` 仅允许用于离线可达性诊断，严禁用于物理执行；
3. 强制核验 cuRobo 导入路径必须位于项目内 `third_party/curobo/` 下。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.kinematics.rm4d import XARM6_COMFORT_LIMITS_DEG
from mobile_manipulator.project_paths import KINEMATICS_URDF, MOBILE_MANIPULATOR_ROOT
from mobile_manipulator.tasks.grasp_executor_6dof import (
    DEFAULT_TCP_OFFSET_Z_M,
    OFFLINE_USD_COLLIDERS_PATH,
    PARALLEL_FINGER_CENTER_Z_M,
    PARALLEL_FINGER_CLOSED_OFFSET_Y_M,
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_MIN_GAP_M,
    PARALLEL_FINGER_Q_MAX_M,
)
from mobile_manipulator.tasks.graspability import FINGER_TARGET_CENTER_OFFSET_M, load_arm_joint_limits


THIRD_PARTY_CUROBO_ROOT = (MOBILE_MANIPULATOR_ROOT / 'third_party' / 'curobo').resolve()
GENERATED_CUROBO_ASSETS_DIR = MOBILE_MANIPULATOR_ROOT / 'generated' / 'curobo_models'

# 舒适工作包络内的安全待机展开位（位于 base_footprint 上方、远低于 35 cm 货架顶板，全部关节严格在 comfort 限位内）
# q_home = [-4.0°, -94.0°, -2.6°, -0.5°, +97.2°, -2.3°] 因折叠停靠在 q2/q3 超出舒适区间；
# 仅在从 q_home 起步时先验证无碰展开到 q_ready_comfort，再交由 cuRobo 在严格舒适限位内全程规划。
Q_READY_COMFORT_RAD = np.deg2rad(np.array([-4.0, -55.0, -60.0, 0.0, 115.0, -2.3], dtype=np.float64))

# 预分配给 attached_object（持物扫掠包络）的球槽数量（3x3x3 = 27）
ATTACHED_OBJECT_MAX_SPHERES = 27
# 每根平行手指的球数量（2x2x4 = 16，精确贴合 32.0 x 31.93 x 66.93 mm 平面）
FINGER_SPHERES_COUNT = 16


def assert_project_local_curobo() -> tuple[Path, str]:
    """断言实际导入的 curobo 严格来自项目内部 third_party/curobo 目录。"""
    import curobo

    curobo_file = Path(curobo.__file__).resolve()
    if not curobo_file.is_relative_to(THIRD_PARTY_CUROBO_ROOT):
        raise RuntimeError(
            f'cuRobo imported from outside project third_party directory: {curobo_file} '
            f'(expected under {THIRD_PARTY_CUROBO_ROOT}). Set PYTHONPATH to third_party/curobo.'
        )
    return curobo_file, str(getattr(curobo, '__version__', 'unknown'))


def get_joint_limits_rad(limit_mode: str = 'comfort', urdf_path: Path = KINEMATICS_URDF) -> np.ndarray:
    """返回 (6, 2) 关节弧度限位：'comfort' 为现行冻结舒适保护限位；'raw_hw_offline_diag_only' 仅限离线诊断。"""
    raw = load_arm_joint_limits(urdf_path)
    if limit_mode == 'comfort':
        comf = np.deg2rad(np.asarray(XARM6_COMFORT_LIMITS_DEG, dtype=np.float64))
        return np.column_stack([
            np.maximum(raw[:, 0], comf[:, 0]),
            np.minimum(raw[:, 1], comf[:, 1]),
        ])
    if limit_mode == 'raw_hw_offline_diag_only':
        return raw.astype(np.float64)
    raise ValueError(f"Unsupported limit_mode={limit_mode!r}; expected 'comfort' or 'raw_hw_offline_diag_only'")


def pack_box_inscribed_spheres(
    local_min: np.ndarray | list[float] | tuple[float, float, float],
    local_max: np.ndarray | list[float] | tuple[float, float, float],
    *,
    grid_xyz: tuple[int, int, int] | None = None,
    max_spheres: int | None = None,
    face_padding_m: float = 0.0,
) -> list[dict[str, Any]]:
    """用精确面贴合内接球网格填充局部轴对齐包围盒 [local_min, local_max]。

    核心几何性质：
    - 半径 r = min(hx / nx, hy / ny, hz / nz) + face_padding_m；
    - 当 face_padding_m = 0 时，最外层球面在所有 6 个盒面上精确相切（0.0 mm 平面膨胀！），
      避免窄通道（如 C03/C04 掌隙、C10 邻物通道、025_mug 杯腔）因球体过膨胀导致虚假碰撞。
    - 每个轴的球心均匀分布在 [lo + r, hi - r]，若某轴盒厚 <= 2r 则居中单点放置。
    """
    lo = np.asarray(local_min, dtype=np.float64)
    hi = np.asarray(local_max, dtype=np.float64)
    size = np.maximum(hi - lo, 1e-4)

    if grid_xyz is None:
        # 根据长宽比自动选择紧凑网格，使球半径接近最短边半径且不超过 max_spheres
        min_dim = float(np.min(size))
        r_target = 0.5 * min_dim
        nx = max(1, int(math.ceil(size[0] / max(2.0 * r_target, 1e-4))))
        ny = max(1, int(math.ceil(size[1] / max(2.0 * r_target, 1e-4))))
        nz = max(1, int(math.ceil(size[2] / max(2.0 * r_target, 1e-4))))
        if max_spheres is not None:
            while nx * ny * nz > max_spheres:
                # 缩减当前球数最多的轴
                idx = int(np.argmax([nx, ny, nz]))
                if [nx, ny, nz][idx] <= 1:
                    break
                if idx == 0:
                    nx -= 1
                elif idx == 1:
                    ny -= 1
                else:
                    nz -= 1
        grid_xyz = (nx, ny, nz)

    nx, ny, nz = (max(1, int(g)) for g in grid_xyz)
    # 取各轴步长半径中的最小值作为精确内接半径，确保 6 个盒面均不向外溢出
    r_inscribed = 0.5 * min(size[0] / nx, size[1] / ny, size[2] / nz)
    r = max(0.002, float(r_inscribed + face_padding_m))

    def _axis_centers(a_lo: float, a_hi: float, n: int) -> np.ndarray:
        if n == 1 or (a_hi - a_lo) <= 2.0 * r + 1e-9:
            return np.array([0.5 * (a_lo + a_hi)], dtype=np.float64)
        return np.linspace(a_lo + r, a_hi - r, n)

    xs = _axis_centers(float(lo[0]), float(hi[0]), nx)
    ys = _axis_centers(float(lo[1]), float(hi[1]), ny)
    zs = _axis_centers(float(lo[2]), float(hi[2]), nz)

    spheres: list[dict[str, Any]] = []
    for x in xs:
        for y in ys:
            for z in zs:
                spheres.append({
                    'center': [round(float(x), 6), round(float(y), 6), round(float(z), 6)],
                    'radius': round(float(r), 6),
                })
    return spheres


def compute_parallel_finger_spheres_in_link6(
    finger_gap_m: float = PARALLEL_FINGER_MAX_GAP_M,
) -> tuple[np.ndarray, np.ndarray]:
    """计算给定平行夹爪内净空 `finger_gap_m` 下，左右指在 `xarm_link6` 局部系中的精确球体 (16, 4) [x, y, z, r]。

    严格复现 `UsdCollisionValidator._finger_offsets` 与 `parallel_gripper_usd_colliders.json`：
    - 手指碰撞箱尺寸: [0.03200000, 0.03192934, 0.06692934] m（半长 [0.016, 0.01596467, 0.03346467]）
    - 手指中心相对 xarm_link6: [0, ±y_off, 0.1285] m，其中 y_off = 0.01696467 + clip(0.5*(gap - 0.002), 0, 0.043)
    - 采用 2x2x4 = 16 球精准内接（r = 7.982 mm），全部 6 个指面 0.00 mm 过膨胀。
    """
    q_pris = float(np.clip(0.5 * (float(finger_gap_m) - PARALLEL_FINGER_MIN_GAP_M), 0.0, PARALLEL_FINGER_Q_MAX_M))
    y_off = PARALLEL_FINGER_CLOSED_OFFSET_Y_M + q_pris
    hx, hy, hz = 0.01600000, 0.01596467, 0.03346467
    z_c = PARALLEL_FINGER_CENTER_Z_M

    left_list = pack_box_inscribed_spheres(
        [-hx, y_off - hy, z_c - hz],
        [+hx, y_off + hy, z_c + hz],
        grid_xyz=(2, 2, 4),
    )
    right_list = pack_box_inscribed_spheres(
        [-hx, -y_off - hy, z_c - hz],
        [+hx, -y_off + hy, z_c + hz],
        grid_xyz=(2, 2, 4),
    )
    left_arr = np.array([[*s['center'], s['radius']] for s in left_list], dtype=np.float32)
    right_arr = np.array([[*s['center'], s['radius']] for s in right_list], dtype=np.float32)
    assert left_arr.shape == (FINGER_SPHERES_COUNT, 4)
    assert right_arr.shape == (FINGER_SPHERES_COUNT, 4)
    return left_arr, right_arr


def compute_held_object_spheres_in_link6(
    local_min: tuple[float, float, float] | np.ndarray,
    local_max: tuple[float, float, float] | np.ndarray,
    T_link6_obj: np.ndarray,
    *,
    max_spheres: int = ATTACHED_OBJECT_MAX_SPHERES,
    bottom_trim_m: float = 0.0,
) -> np.ndarray:
    """将 HeldObjectSpec 的局部 OBB 用内接球填充并变换至 `xarm_link6` 系，输出固定长度 (max_spheres, 4)。

    多余槽位半径置为 -100.0（cuRobo 忽略负半径球）。
    `bottom_trim_m > 0` 可用于在微抬起步瞬间对紧贴支撑面的底面做受控微缩，避免初始接触零净空导致 TrajOpt 起点判碰。
    """
    lo = np.asarray(local_min, dtype=np.float64).copy()
    hi = np.asarray(local_max, dtype=np.float64).copy()
    if bottom_trim_m > 0.0 and (hi[2] - lo[2]) > bottom_trim_m + 0.010:
        lo[2] += float(bottom_trim_m)

    # 在 <= max_spheres 预算下尽量用细网格减少角部误差
    size = np.maximum(hi - lo, 0.010)
    # 选取 (nx, ny, nz) 使 nx*ny*nz <= max_spheres 且单轴步长尽量均匀
    best_grid = (2, 2, 2)
    best_score = -1.0
    for nx in range(1, 5):
        for ny in range(1, 5):
            for nz in range(1, 5):
                if nx * ny * nz > max_spheres:
                    continue
                r = 0.5 * min(size[0] / nx, size[1] / ny, size[2] / nz)
                # 体积覆盖率 proxy：优先覆盖尽量多球体同时球不太碎
                vol_ratio = (nx * ny * nz * (4.0 / 3.0) * math.pi * (r ** 3)) / max(float(np.prod(size)), 1e-9)
                # 兼顾最大未覆盖跨度
                max_step = max(size[0] / nx, size[1] / ny, size[2] / nz)
                sc = -max_step + 0.02 * min(vol_ratio, 1.0)
                if sc > best_score:
                    best_score = sc
                    best_grid = (nx, ny, nz)

    sph_obj = pack_box_inscribed_spheres(lo, hi, grid_xyz=best_grid)
    T = np.asarray(T_link6_obj, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]

    out = np.zeros((max_spheres, 4), dtype=np.float32)
    out[:, 3] = -100.0
    for i, s in enumerate(sph_obj[:max_spheres]):
        c_l6 = R @ np.asarray(s['center'], dtype=np.float64) + t
        out[i, :3] = c_l6.astype(np.float32)
        out[i, 3] = float(s['radius'])
    return out


def build_clean_xarm6_urdf(
    out_urdf_path: Path,
    *,
    limit_mode: str = 'comfort',
    source_urdf_path: Path = KINEMATICS_URDF,
) -> Path:
    """从项目冻结的 `kinematics_v02.urdf` 程序化提取干净的 6-DoF xArm6 URDF（供 cuRobo 解析）。

    保留：
    - `base_footprint -> base_link -> xarm_link_base -> xarm_link1..6 -> xarm_link_eef -> xarm_xarm_gripper_base_link`
      全部固定与旋转关节的精确 xyz / rpy / axis（逐位拷贝，无人工抄写偏差）；
    - 新增固定挂载子连杆（挂在 `xarm_link6` 下）：
      * `xarm_left_finger` / `xarm_right_finger`（原点与 `xarm_link6` 重合，球体在 `xarm_link6` 系动态更新以支持任意开合宽度）
      * `attached_object`（原点与 `xarm_link6` 重合，球体按 `HeldObjectSpec` 动态更新）
      * `xarm_tcp_142` (`xyz="0 0 0.142"`) 与 `xarm_tcp_155` (`xyz="0 0 0.155"`) 用于 FK/TCP 一致性直接核验；
    - 去除旧版旋转夹爪（`xarm_drive_joint` 及 mimic 链）与 `kinematics_v02.urdf` L191 的孤立文本噪声。
    """
    src_root = ET.parse(source_urdf_path).getroot()
    joints_by_child: dict[str, ET.Element] = {}
    for j in src_root.findall('joint'):
        ch = j.find('child')
        if ch is not None:
            joints_by_child[ch.get('link')] = j

    # 沿 base_footprint -> xarm_xarm_gripper_base_link 收集精确链条
    chain_links = ['xarm_xarm_gripper_base_link']
    cur = chain_links[0]
    while cur != 'base_footprint':
        if cur not in joints_by_child:
            raise ValueError(f'Missing parent joint for {cur} in {source_urdf_path}')
        par = joints_by_child[cur].find('parent').get('link')
        chain_links.append(par)
        cur = par
    chain_links.reverse()

    limits_rad = get_joint_limits_rad(limit_mode=limit_mode, urdf_path=source_urdf_path)
    joint_limit_map = {
        name: (float(limits_rad[i, 0]), float(limits_rad[i, 1]))
        for i, name in enumerate(ARM_CONTROL_CFG.joint_names)
    }

    robot_el = ET.Element('robot', {'name': f'car_with_xarm_curobo_{limit_mode}'})

    extra_fixed_links = [
        ('xarm_left_finger', 'xarm_link6', '0 0 0', '0 0 0'),
        ('xarm_right_finger', 'xarm_link6', '0 0 0', '0 0 0'),
        ('attached_object', 'xarm_link6', '0 0 0', '0 0 0'),
        ('xarm_tcp_142', 'xarm_link6', f'0 0 {DEFAULT_TCP_OFFSET_Z_M:.6f}', '0 0 0'),
        ('xarm_tcp_155', 'xarm_link6', f'0 0 {FINGER_TARGET_CENTER_OFFSET_M:.6f}', '0 0 0'),
    ]

    for lname in chain_links:
        ET.SubElement(robot_el, 'link', {'name': lname})
    for lname, *_ in extra_fixed_links:
        ET.SubElement(robot_el, 'link', {'name': lname})

    for lname in chain_links[1:]:
        src_j = joints_by_child[lname]
        jname = src_j.get('name')
        jtype = src_j.get('type')
        new_j = ET.SubElement(robot_el, 'joint', {'name': jname, 'type': jtype})
        ET.SubElement(new_j, 'parent', {'link': src_j.find('parent').get('link')})
        ET.SubElement(new_j, 'child', {'link': lname})
        orig = src_j.find('origin')
        if orig is not None:
            ET.SubElement(new_j, 'origin', {'xyz': orig.get('xyz', '0 0 0'), 'rpy': orig.get('rpy', '0 0 0')})
        if jtype != 'fixed':
            ax = src_j.find('axis')
            ET.SubElement(new_j, 'axis', {'xyz': ax.get('xyz', '0 0 1') if ax is not None else '0 0 1'})
            src_lim = src_j.find('limit')
            lo, hi = joint_limit_map[jname]
            vel = src_lim.get('velocity', '3.14') if src_lim is not None else '3.14'
            eff = src_lim.get('effort', '50.0') if src_lim is not None else '50.0'
            ET.SubElement(new_j, 'limit', {
                'lower': f'{lo:.10f}',
                'upper': f'{hi:.10f}',
                'velocity': str(vel),
                'effort': str(eff),
            })

    for lname, pname, xyz, rpy in extra_fixed_links:
        fj = ET.SubElement(robot_el, 'joint', {'name': f'{lname}_fixed_joint', 'type': 'fixed'})
        ET.SubElement(fj, 'parent', {'link': pname})
        ET.SubElement(fj, 'child', {'link': lname})
        ET.SubElement(fj, 'origin', {'xyz': xyz, 'rpy': rpy})

    out_urdf_path = Path(out_urdf_path)
    out_urdf_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(robot_el)
    ET.indent(tree, space='  ')
    tree.write(out_urdf_path, encoding='utf-8', xml_declaration=True)
    return out_urdf_path


def build_xarm6_collision_spheres_from_usd_cache(
    cache_path: Path = OFFLINE_USD_COLLIDERS_PATH,
    *,
    finger_gap_m: float = PARALLEL_FINGER_MAX_GAP_M,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """从冻结 USD 碰撞缓存构建各连杆高精度内接球模型，并返回几何近似误差审计。"""
    raw = json.loads(Path(cache_path).read_text(encoding='utf-8'))
    by_body: dict[str, list[dict[str, Any]]] = {}
    for sh in raw['robot_shapes']:
        if sh.get('enabled') and 'local_min' in sh:
            by_body.setdefault(str(sh['body']), []).append(sh)

    # 每个连杆选择紧凑的球网格密度，兼顾精度与 RTX 2060 显存/算力：
    # - base_footprint: 车体/轮子/arm_base+mid360（用于自碰撞防打车）
    # - xarm_link1..5: 关节臂身
    # - xarm_link6: 含腕部法兰 + 夹爪掌基 + 偏置 +80.4mm 的 D435 相机支架，采用 3x3x4 = 36 球精细贴合！
    # - xarm_left/right_finger: 各 2x2x4 = 16 球，0.00 mm 面膨胀！
    spheres: dict[str, list[dict[str, Any]]] = {}
    fidelity_audit: dict[str, Any] = {}

    # 1) base_footprint（6 个子形状分别填充）
    base_sphs: list[dict[str, Any]] = []
    for sh in by_body.get('base_footprint', []):
        p = str(sh['path'])
        lo, hi = sh['local_min'], sh['local_max']
        if p.endswith('/box'):
            base_sphs.extend(pack_box_inscribed_spheres(lo, hi, grid_xyz=(4, 3, 1)))
        elif p.endswith('/cylinder'):
            # 轮子圆柱近似：2 个球沿圆周/高度覆盖
            base_sphs.extend(pack_box_inscribed_spheres(lo, hi, grid_xyz=(2, 1, 2)))
        else:
            # merged mid360 + link_base: 保持精确贴合 local_min/local_max 防止与 q_home 指尖假碰
            base_sphs.extend(pack_box_inscribed_spheres(lo, hi, grid_xyz=(3, 1, 2)))
    spheres['base_footprint'] = base_sphs

    # 2) xarm_link1..5 + xarm_link6 (含 D435 支架)
    link_grids = {
        'xarm_link1': (2, 2, 3),
        'xarm_link2': (2, 5, 2),
        'xarm_link3': (2, 3, 2),
        'xarm_link4': (2, 2, 3),
        'xarm_link5': (3, 2, 2),
        'xarm_link6': (3, 3, 4),  # 覆盖 118.2 x 103.1 x 130.1 mm 掌部 + D435 支架 OBB
    }
    for lname, gxyz in link_grids.items():
        shs = by_body.get(lname, [])
        if not shs:
            raise ValueError(f'Missing collider for {lname} in {cache_path}')
        lsphs: list[dict[str, Any]] = []
        for sh in shs:
            lsphs.extend(pack_box_inscribed_spheres(sh['local_min'], sh['local_max'], grid_xyz=gxyz))
        spheres[lname] = lsphs

    # 3) 平行双指（在 xarm_link6 系）
    lf_arr, rf_arr = compute_parallel_finger_spheres_in_link6(finger_gap_m=finger_gap_m)
    spheres['xarm_left_finger'] = [
        {'center': [float(r[0]), float(r[1]), float(r[2])], 'radius': float(r[3])}
        for r in lf_arr
    ]
    spheres['xarm_right_finger'] = [
        {'center': [float(r[0]), float(r[1]), float(r[2])], 'radius': float(r[3])}
        for r in rf_arr
    ]

    # 4) 持物占位球槽（初始禁用 r = -100.0）
    spheres['attached_object'] = [
        {'center': [0.0, 0.0, 0.0], 'radius': -100.0}
        for _ in range(ATTACHED_OBJECT_MAX_SPHERES)
    ]

    # 5) 逐连杆审计：验证球体相对原 USD OBB 的面外溢出量（必须 <= 0.05 mm）与表面覆盖距离
    rng = np.random.default_rng(20261218)
    for lname in ('xarm_link1', 'xarm_link2', 'xarm_link3', 'xarm_link4', 'xarm_link5', 'xarm_link6', 'xarm_left_finger', 'xarm_right_finger'):
        if lname in ('xarm_left_finger', 'xarm_right_finger'):
            q_pris = float(np.clip(0.5 * (float(finger_gap_m) - PARALLEL_FINGER_MIN_GAP_M), 0.0, PARALLEL_FINGER_Q_MAX_M))
            y_off = PARALLEL_FINGER_CLOSED_OFFSET_Y_M + q_pris
            yc = y_off if 'left' in lname else -y_off
            lo = np.array([-0.016, yc - 0.01596467, PARALLEL_FINGER_CENTER_Z_M - 0.03346467])
            hi = np.array([+0.016, yc + 0.01596467, PARALLEL_FINGER_CENTER_Z_M + 0.03346467])
        else:
            lo = np.asarray(by_body[lname][0]['local_min'], dtype=np.float64)
            hi = np.asarray(by_body[lname][0]['local_max'], dtype=np.float64)
        centers = np.array([s['center'] for s in spheres[lname]], dtype=np.float64)
        radii = np.array([s['radius'] for s in spheres[lname]], dtype=np.float64)
        # 检查 6 个盒面的最大外溢（正值表示超出 OBB）
        protr_lo = np.max(lo[None, :] - (centers - radii[:, None]))
        protr_hi = np.max((centers + radii[:, None]) - hi[None, :])
        max_face_overrun_mm = float(max(0.0, protr_lo, protr_hi) * 1000.0)
        # 随机采样 OBB 6 个面上的点，计算到最近球面的最大内缩（角/棱处最大未覆盖深度）
        pts = []
        for ax in range(3):
            for side in (0, 1):
                p = rng.uniform(lo, hi, size=(400, 3))
                p[:, ax] = lo[ax] if side == 0 else hi[ax]
                pts.append(p)
        surf_pts = np.concatenate(pts, axis=0)
        dists = np.linalg.norm(surf_pts[:, None, :] - centers[None, :, :], axis=2) - radii[None, :]
        min_d = np.min(dists, axis=1)
        fidelity_audit[lname] = dict(
            n_spheres=len(spheres[lname]),
            sphere_radius_mm=round(float(radii[0]) * 1000.0, 2),
            obb_size_mm=[round(float(v) * 1000.0, 2) for v in (hi - lo)],
            max_face_overrun_mm=round(max_face_overrun_mm, 3),
            surface_median_undercut_mm=round(float(np.median(np.maximum(min_d, 0.0))) * 1000.0, 2),
            surface_p95_undercut_mm=round(float(np.percentile(np.maximum(min_d, 0.0), 95)) * 1000.0, 2),
            surface_max_corner_undercut_mm=round(float(np.max(np.maximum(min_d, 0.0))) * 1000.0, 2),
        )

    total_spheres = sum(len(v) for v in spheres.values())
    fidelity_audit['_summary'] = dict(
        total_spheres_including_attached_slots=int(total_spheres),
        active_robot_spheres=int(total_spheres - ATTACHED_OBJECT_MAX_SPHERES),
        attached_object_slots=int(ATTACHED_OBJECT_MAX_SPHERES),
    )
    return spheres, fidelity_audit


def build_curobo_robot_config_dict(
    *,
    limit_mode: str = 'comfort',
    tool_frames: list[str] | None = None,
    finger_gap_m: float = PARALLEL_FINGER_MAX_GAP_M,
    urdf_dir: Path = GENERATED_CUROBO_ASSETS_DIR,
    collision_sphere_buffer: float = 0.002,
) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    """构造完整的 cuRobo v2 `robot_cfg` 字典（可直接传给 `MotionPlannerCfg.create(robot=...)` 或 `KinematicsCfg.from_data_dict`）。

    关键说明：
    - `self_collision_ignore` 严格对齐 `UsdCollisionValidator.check_path` 的物理非相邻对：
      仅忽略拓扑相邻/刚性固连对，保留：
      * `xarm_link6 / left_finger / right_finger` <-> `base_footprint / link1 / link2 / link3`
      * `xarm_link3 / link4 / link5` <-> `base_footprint`
      * `attached_object` <-> `base_footprint / link1 / link2 / link3 / link4`
    - `default_joint_position` 严格落在 `XARM6_COMFORT_LIMITS_DEG` 内（使用 `Q_READY_COMFORT_RAD`），
      避免 cuRobo warmup 或 nullspace 正则将机械臂拉向限位边界外。
    - `cspace_distance_weight` / `null_space_weight` 对 J4/J6 略作温和加权，减少不必要的腕部大绕转。
    """
    urdf_path = build_clean_xarm6_urdf(
        Path(urdf_dir) / f'xarm6_parallel_{limit_mode}.urdf',
        limit_mode=limit_mode,
    )
    spheres, fidelity_audit = build_xarm6_collision_spheres_from_usd_cache(finger_gap_m=finger_gap_m)

    collision_links = [
        'base_footprint',
        'xarm_link1',
        'xarm_link2',
        'xarm_link3',
        'xarm_link4',
        'xarm_link5',
        'xarm_link6',
        'xarm_left_finger',
        'xarm_right_finger',
        'attached_object',
    ]

    # 精确对应物理相邻/固连关系（cuRobo 自动对称化 self_collision_ignore）
    self_collision_ignore = {
        'base_footprint': ['xarm_link1', 'xarm_link2'],
        'xarm_link1': ['xarm_link2', 'xarm_link3', 'xarm_link4', 'xarm_link5'],
        'xarm_link2': ['xarm_link3', 'xarm_link4', 'xarm_link5'],
        'xarm_link3': ['xarm_link4', 'xarm_link5'],
        'xarm_link4': ['xarm_link5', 'xarm_link6', 'xarm_left_finger', 'xarm_right_finger'],
        'xarm_link5': ['xarm_link6', 'xarm_left_finger', 'xarm_right_finger', 'attached_object'],
        'xarm_link6': ['xarm_left_finger', 'xarm_right_finger', 'attached_object'],
        'xarm_left_finger': ['xarm_right_finger', 'attached_object'],
        'xarm_right_finger': ['attached_object'],
    }
    self_collision_buffer = {k: 0.002 for k in collision_links}
    self_collision_buffer['attached_object'] = 0.001

    default_q = Q_READY_COMFORT_RAD.tolist()
    if tool_frames is None:
        tool_frames = ['xarm_link6']

    robot_dict: dict[str, Any] = {
        'robot_cfg': {
            'kinematics': {
                'format_version': 2.0,
                'urdf_path': str(urdf_path.resolve()),
                'asset_root_path': str(urdf_path.parent.resolve()),
                'base_link': 'base_footprint',
                'tool_frames': list(tool_frames),
                'collision_link_names': collision_links,
                'collision_spheres': spheres,
                'collision_sphere_buffer': float(collision_sphere_buffer),
                'self_collision_ignore': self_collision_ignore,
                'self_collision_buffer': self_collision_buffer,
                'grasp_contact_link_names': ['xarm_left_finger', 'xarm_right_finger', 'attached_object'],
                'cspace': {
                    'joint_names': list(ARM_CONTROL_CFG.joint_names),
                    'default_joint_position': default_q,
                    'cspace_distance_weight': [1.0, 1.0, 1.0, 1.2, 1.0, 1.2],
                    'null_space_weight': [1.0, 1.0, 1.0, 1.5, 1.0, 1.5],
                    'max_acceleration': 8.0,
                    'max_jerk': 200.0,
                    'position_limit_clip': 0.0,
                },
                'use_global_cumul': True,
            },
            'load_dynamics': False,
        }
    }
    return robot_dict, urdf_path, fidelity_audit
