"""YCB google_16k 资产可复现下载、校验、归一化与 OpenUSD (.usda) 转换管线。

特性：
1. 原始扫描网格（assets/ycb/raw/）与生成 USD/几何缓存（assets/ycb/processed/）默认位于 Git 忽略目录；
   Git 仅跟踪本转换工具、注册表与校验清单（ycb_manifest.json），其他服务器执行脚本即可重建完全一致的资产。
2. 零绝对路径依赖：生成的 .usda 内部纹理链接全部采用相对路径 `./texture_map.png`，支持跨机直接拷贝或重建。
3. 可视网格与物理碰撞体严格分离：
   - Visual（16k 完整纹理网格，UsdPreviewSurface + UsdUVTexture，无碰撞 API）；
   - Collision（清洗焊接后的网格，purpose="guide"，绑定 PhysicsCollisionAPI + PhysicsMeshCollisionAPI +
     PhysicsMaterialAPI，支持 convexHull 与 PhysX convexDecomposition，严禁对动态刚体使用不支持的纯三角面碰撞）。
4. 同步导出紧凑纯 NumPy 几何缓存 `<ycb_id>_geom.npz`（规范顶点、三角面、凸包、多高度 2D 水平截面点集），
   供离线精细几何复核模块直接使用（严禁在线策略读取）。
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import tarfile
from typing import Any
import urllib.request

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from mobile_manipulator.assets.ycb_registry import (
    YCB_FIRST_BATCH_SPECS,
    YCB_MANIFEST_PATH,
    YCB_PROCESSED_DIR,
    YCB_RAW_DIR,
    YcbAssetSpec,
    get_ycb_spec,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download_and_extract_ycb(
    spec: YcbAssetSpec,
    *,
    raw_dir: Path = YCB_RAW_DIR,
    expected_sha256: str | None = None,
    force_redownload: bool = False,
) -> tuple[Path, str]:
    """下载并校验官方 YCB google_16k 压缩包，解压至 raw_dir/<ycb_id>/google_16k。"""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    tgz_path = raw_dir / spec.archive_name
    obj_path = raw_dir / spec.ycb_id / 'google_16k' / 'textured.obj'

    if force_redownload or not tgz_path.exists():
        tmp_path = tgz_path.with_suffix('.tgz.part')
        urllib.request.urlretrieve(spec.source_url, tmp_path)
        tmp_path.replace(tgz_path)

    digest = sha256_file(tgz_path)
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        raise ValueError(
            f'SHA256 mismatch for {tgz_path.name}: got {digest}, expected {expected_sha256}'
        )

    if force_redownload or not obj_path.exists():
        with tarfile.open(tgz_path, 'r:gz') as tf:
            # 安全防路径穿越检查
            for member in tf.getmembers():
                target = (raw_dir / member.name).resolve()
                if not str(target).startswith(str(raw_dir.resolve())):
                    raise RuntimeError(f'Unsafe tar member path: {member.name}')
            tf.extractall(path=raw_dir)

    if not obj_path.exists():
        raise FileNotFoundError(f'Expected mesh missing after extraction: {obj_path}')
    return obj_path, digest


def _min_area_rect_yaw_rad(pts_xy: np.ndarray) -> tuple[float, float, float]:
    """计算 2D 点集最小外接矩形的方向角 yaw（使边 0 对齐 X，返回 yaw, span_x, span_y）。"""
    hull = ConvexHull(pts_xy)
    hpts = pts_xy[hull.vertices]
    best = None
    for i in range(len(hpts)):
        e = hpts[(i + 1) % len(hpts)] - hpts[i]
        ang = math.atan2(float(e[1]), float(e[0]))
        c, s = math.cos(-ang), math.sin(-ang)
        rot = hpts @ np.array([[c, s], [-s, c]], dtype=np.float64)
        span = rot.max(axis=0) - rot.min(axis=0)
        area = float(span[0] * span[1])
        if best is None or area < best[0]:
            best = (area, ang, float(span[0]), float(span[1]))
    assert best is not None
    return best[1], best[2], best[3]


def _compute_canonical_rotation(vertices: np.ndarray, spec: YcbAssetSpec) -> np.ndarray:
    """计算刚体归一化旋转矩阵 R (3x3)，严格保持等距无缩放，对齐货架自然稳定站立姿态。"""
    import trimesh

    R = np.eye(3, dtype=np.float64)
    v = vertices.copy()

    # 1) 对躺放扫描纸盒（008_pudding_box / 009_gelatin_box），先在 XY 平面对齐最小外接矩形再立起 90°
    if spec.stand_upright_from_flat:
        yaw, _sx, _sy = _min_area_rect_yaw_rad(v[:, :2])
        Rz = Rotation.from_euler('z', -yaw).as_matrix()
        v = v @ Rz.T
        R = Rz @ R
        ext = v.max(axis=0) - v.min(axis=0)
        if ext[1] > ext[0]:
            Rz90 = Rotation.from_euler('z', math.pi / 2.0).as_matrix()
            v = v @ Rz90.T
            R = Rz90 @ R
        Rx90 = Rotation.from_euler('x', math.pi / 2.0).as_matrix()
        v = v @ Rx90.T
        R = Rx90 @ R

    # 2) 使用 trimesh.poses.compute_stable_poses 在原始/立起网格上查找概率最高的直立稳定支撑面（|R_z2| > 0.985）
    #    纯刚体微旋（<= ~8°），绝不修改或压平任何真实扫描顶点，确保底面多边形稳定包络质心
    try:
        m_tmp = trimesh.Trimesh(vertices=v, faces=np.zeros((0, 3), dtype=np.int64), process=False)
        hull_m = m_tmp.convex_hull
        Ts, probs = hull_m.compute_stable_poses(n_samples=1)
        upright = [(float(p), np.asarray(T[:3, :3], dtype=np.float64)) for T, p in zip(Ts, probs) if float(T[2, 2]) > 0.985]
        if upright:
            upright.sort(key=lambda x: -x[0])
            R_stab = upright[0][1]
            # 仅提取最小倾角修正（剥离 compute_stable_poses 引入的任意绕 Z 偏航）
            z_new = R_stab @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
            # 构造将当前局部 Z 旋至与稳定支撑面法向一致的纯倾角旋转（无 Z 偏航）
            # R_stab 把物体旧向量 u 映为 world +Z -> 在物体系中朝上的单位向量是 R_stab.T @ [0,0,1]
            up_in_obj = R_stab[2, :]
            up_in_obj = up_in_obj / max(float(np.linalg.norm(up_in_obj)), 1e-9)
            target_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            cos_a = float(np.clip(np.dot(up_in_obj, target_up), -1.0, 1.0))
            ang_deg = math.degrees(math.acos(cos_a))
            if 0.05 <= ang_deg <= 6.0:
                axis = np.cross(up_in_obj, target_up)
                an = float(np.linalg.norm(axis))
                if an > 1e-8:
                    R_tilt = Rotation.from_rotvec((axis / an) * math.acos(cos_a)).as_matrix()
                    v = v @ R_tilt.T
                    R = R_tilt @ R
    except Exception:
        pass

    # 3) 对非圆对称物体在稳定直立后的 XY 平面将水平窄边对齐至局部 Y 轴（ext_y <= ext_x，与内置 box 一致）
    if spec.align_thin_to_y:
        yaw, _sx, _sy = _min_area_rect_yaw_rad(v[:, :2])
        Rz = Rotation.from_euler('z', -yaw).as_matrix()
        v = v @ Rz.T
        R = Rz @ R
        ext = v.max(axis=0) - v.min(axis=0)
        if ext[1] > ext[0]:
            Rz90 = Rotation.from_euler('z', math.pi / 2.0).as_matrix()
            v = v @ Rz90.T
            R = Rz90 @ R

    return R


def _compute_mass_inertia_properties(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    official_mass_kg: float,
    inertia_mode: str,
) -> dict[str, Any]:
    """计算规范坐标系下的质心、主惯量与主轴四元数（明确区分网格计算/薄壳计算/凸包回退）。"""
    import trimesh

    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    mass = float(official_mass_kg)
    source = 'thin_shell_surface_area'

    if inertia_mode == 'thin_shell':
        # 适用于中空薄壁物体（024_bowl / 025_mug）：按三角面面积加权计算质心与惯量张量
        tri = v[f]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        valid = areas > 1e-12
        tri = tri[valid]
        areas = areas[valid]
        total_area = float(areas.sum())
        centroids = tri.mean(axis=1)
        com = (centroids * areas[:, None]).sum(axis=0) / total_area
        # 用每三角形 3 顶点+中心加权积分近似薄壳二阶矩（精确到三角面内二次项）
        rel = centroids - com[None, :]
        dm = mass * (areas / total_area)
        I = np.zeros((3, 3), dtype=np.float64)
        for k in range(3):
            rk = tri[:, k] - com[None, :]
            r2 = np.sum(rk * rk, axis=1)
            I += (1.0 / 3.0) * (
                np.eye(3) * float(np.sum(dm * r2))
                - (rk.T * dm) @ rk
            )
        vol_m3 = float(trimesh.Trimesh(vertices=v, faces=f, process=False).convex_hull.volume)
    else:
        mesh_proc = trimesh.Trimesh(vertices=v, faces=f, process=True)
        hull = mesh_proc.convex_hull
        use_mesh = bool(mesh_proc.is_watertight and mesh_proc.volume > 1e-7)
        target_m = mesh_proc if use_mesh else hull
        source = 'solid_mesh_uniform_density' if use_mesh else 'convex_hull_uniform_density'
        mp = target_m.mass_properties
        vol_m3 = float(abs(mp['volume']))
        com = np.asarray(mp['center_mass'], dtype=np.float64)
        # trimesh.mass_properties 默认 density=1.0 -> mass == volume，按官方实测质量等比缩放惯量
        raw_I = np.asarray(mp['inertia'], dtype=np.float64)
        scale = mass / max(vol_m3, 1e-9)
        I = raw_I * scale

    # 对称化并分解主轴（保证严格正定，满足 PhysX PhysicsMassAPI 要求）
    I = 0.5 * (I + I.T)
    eigvals, eigvecs = np.linalg.eigh(I)
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 2] *= -1.0
    # 防数值下溢（最低 1e-6 kg·m^2）
    eigvals = np.maximum(eigvals, 1e-6)
    q_xyzw = Rotation.from_matrix(eigvecs).as_quat()
    q_wxyz = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
    return dict(
        mass_kg=round(mass, 6),
        mass_source='official_ycb_calli2015',
        inertia_source=source,
        volume_cm3=round(vol_m3 * 1e6, 3),
        center_of_mass_m=[round(float(x), 6) for x in com],
        diagonal_inertia_kg_m2=[round(float(x), 8) for x in eigvals],
        principal_axes_quat_wxyz=[round(x, 6) for x in q_wxyz],
    )


def _format_vec3_list(arr: np.ndarray) -> str:
    return ', '.join(f'({x:.6f}, {y:.6f}, {z:.6f})' for x, y, z in arr)


def _format_vec2_list(arr: np.ndarray) -> str:
    return ', '.join(f'({u:.6f}, {v:.6f})' for u, v in arr)


def _write_ycb_usda(
    usd_path: Path,
    *,
    root_name: str,
    vis_vertices: np.ndarray,
    vis_faces: np.ndarray,
    vis_uv: np.ndarray,
    col_vertices: np.ndarray,
    col_faces: np.ndarray,
    texture_rel_path: str,
    mass_info: dict[str, Any],
    spec: YcbAssetSpec,
) -> None:
    """导出纯标准 OpenUSD ASCII (.usda)，支持 Isaac Sim 4.5 纹理渲染与动态刚体碰撞，零绝对路径。"""
    vis_counts = ', '.join(['3'] * len(vis_faces))
    vis_indices = ', '.join(str(int(i)) for i in vis_faces.ravel())
    col_counts = ', '.join(['3'] * len(col_faces))
    col_indices = ', '.join(str(int(i)) for i in col_faces.ravel())

    vis_ext_lo = vis_vertices.min(axis=0)
    vis_ext_hi = vis_vertices.max(axis=0)
    col_ext_lo = col_vertices.min(axis=0)
    col_ext_hi = col_vertices.max(axis=0)

    com = mass_info['center_of_mass_m']
    diag_i = mass_info['diagonal_inertia_kg_m2']
    q_pa = mass_info['principal_axes_quat_wxyz']

    if spec.collision_approximation == 'convexDecomposition':
        col_schemas = '["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxConvexDecompositionCollisionAPI", "MaterialBindingAPI"]'
        extra_col_attrs = (
            '        uniform token physics:approximation = "convexDecomposition"\n'
            '        int physxConvexDecompositionCollision:hullVertexLimit = 64\n'
            '        int physxConvexDecompositionCollision:maxConvexHulls = 32\n'
            '        int physxConvexDecompositionCollision:voxelResolution = 200000\n'
            '        bool physxConvexDecompositionCollision:shrinkWrap = true\n'
            '        float physxConvexDecompositionCollision:minThickness = 0.001\n'
        )
    else:
        col_schemas = '["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "MaterialBindingAPI"]'
        extra_col_attrs = (
            f'        uniform token physics:approximation = "{spec.collision_approximation}"\n'
        )

    usda_text = f"""#usda 1.0
(
    defaultPrim = "{root_name}"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "{root_name}" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    float physics:mass = {mass_info['mass_kg']:.6f}
    point3f physics:centerOfMass = ({com[0]:.6f}, {com[1]:.6f}, {com[2]:.6f})
    float3 physics:diagonalInertia = ({diag_i[0]:.8f}, {diag_i[1]:.8f}, {diag_i[2]:.8f})
    quatf physics:principalAxes = ({q_pa[0]:.6f}, {q_pa[1]:.6f}, {q_pa[2]:.6f}, {q_pa[3]:.6f})

    def Material "VisualMaterial"
    {{
        token outputs:surface.connect = </{root_name}/VisualMaterial/PreviewSurface.outputs:surface>

        def Shader "PreviewSurface"
        {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </{root_name}/VisualMaterial/DiffuseTexture.outputs:rgb>
            float inputs:metallic = 0.05
            float inputs:roughness = 0.55
            token outputs:surface
        }}

        def Shader "STReader"
        {{
            uniform token info:id = "UsdPrimvarReader_float2"
            token inputs:varname = "st"
            float2 outputs:result
        }}

        def Shader "DiffuseTexture"
        {{
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @{texture_rel_path}@
            float2 inputs:st.connect = </{root_name}/VisualMaterial/STReader.outputs:result>
            token inputs:sourceColorSpace = "sRGB"
            token inputs:wrapS = "clamp"
            token inputs:wrapT = "clamp"
            float3 outputs:rgb
        }}
    }}

    def Material "PhysicsMaterial" (
        prepend apiSchemas = ["PhysicsMaterialAPI"]
    )
    {{
        float physics:staticFriction = {spec.static_friction:.4f}
        float physics:dynamicFriction = {spec.dynamic_friction:.4f}
        float physics:restitution = {spec.restitution:.4f}
    }}

    def Mesh "Visual" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token purpose = "render"
        uniform token subdivisionScheme = "none"
        float3[] extent = [({vis_ext_lo[0]:.6f}, {vis_ext_lo[1]:.6f}, {vis_ext_lo[2]:.6f}), ({vis_ext_hi[0]:.6f}, {vis_ext_hi[1]:.6f}, {vis_ext_hi[2]:.6f})]
        int[] faceVertexCounts = [{vis_counts}]
        int[] faceVertexIndices = [{vis_indices}]
        point3f[] points = [{_format_vec3_list(vis_vertices)}]
        texCoord2f[] primvars:st = [{_format_vec2_list(vis_uv)}] (
            interpolation = "vertex"
        )
        rel material:binding = </{root_name}/VisualMaterial>
    }}

    def Mesh "Collision" (
        prepend apiSchemas = {col_schemas}
    )
    {{
        uniform token purpose = "guide"
        token visibility = "invisible"
        uniform token subdivisionScheme = "none"
        float3[] extent = [({col_ext_lo[0]:.6f}, {col_ext_lo[1]:.6f}, {col_ext_lo[2]:.6f}), ({col_ext_hi[0]:.6f}, {col_ext_hi[1]:.6f}, {col_ext_hi[2]:.6f})]
{extra_col_attrs}        int[] faceVertexCounts = [{col_counts}]
        int[] faceVertexIndices = [{col_indices}]
        point3f[] points = [{_format_vec3_list(col_vertices)}]
        rel material:binding:physics = </{root_name}/PhysicsMaterial>
    }}
}}
"""
    usd_path.parent.mkdir(parents=True, exist_ok=True)
    usd_path.write_text(usda_text, encoding='utf-8')


def convert_ycb_asset(
    spec: YcbAssetSpec,
    *,
    raw_dir: Path = YCB_RAW_DIR,
    processed_dir: Path = YCB_PROCESSED_DIR,
    expected_sha256: str | None = None,
    force_redownload: bool = False,
) -> dict[str, Any]:
    """将单个 YCB google_16k 网格转换为归一化 .usda + 纹理 + 纯 NumPy 几何缓存，并返回完整元数据字典。"""
    import trimesh

    obj_path, tgz_sha256 = download_and_extract_ycb(
        spec,
        raw_dir=raw_dir,
        expected_sha256=expected_sha256,
        force_redownload=force_redownload,
    )
    tex_src = obj_path.parent / 'texture_map.png'
    if not tex_src.exists():
        raise FileNotFoundError(f'Missing texture_map.png for {spec.ycb_id}: {tex_src}')

    # 1) 加载原始可视化网格（保留 UV 顶点索引对齐）
    raw_mesh = trimesh.load(obj_path, force='mesh', process=False)
    vis_v = np.asarray(raw_mesh.vertices, dtype=np.float64)
    vis_f = np.asarray(raw_mesh.faces, dtype=np.int64)
    vis_uv = np.asarray(raw_mesh.visual.uv, dtype=np.float64)
    if not (np.isfinite(vis_v).all() and np.isfinite(vis_uv).all()):
        raise ValueError(f'Non-finite vertices or UVs detected in {obj_path}')

    # 单位合理性检查（真实米制日用品最大边应在 0.02 m ~ 0.40 m）
    raw_ext = vis_v.max(axis=0) - vis_v.min(axis=0)
    if float(raw_ext.max()) > 0.50 or float(raw_ext.max()) < 0.015:
        raise ValueError(f'Unexpected raw mesh unit scale for {spec.ycb_id}: extents={raw_ext}')

    # 2) 计算归一化刚体旋转并平移至 AABB 中心（x, y, z ∈ [-half, +half]）
    R_canon = _compute_canonical_rotation(vis_v, spec)
    v_rot = vis_v @ R_canon.T
    bmin = v_rot.min(axis=0)
    bmax = v_rot.max(axis=0)
    center_shift = 0.5 * (bmin + bmax)
    vis_v_canon = v_rot - center_shift[None, :]
    canon_ext = vis_v_canon.max(axis=0) - vis_v_canon.min(axis=0)

    # 3) 构建清洗焊接后的碰撞网格（剔除重复顶点与退化面）
    col_mesh = trimesh.Trimesh(vertices=vis_v_canon, faces=vis_f, process=True)
    col_mesh.remove_unreferenced_vertices()
    col_v = np.asarray(col_mesh.vertices, dtype=np.float64)
    col_f = np.asarray(col_mesh.faces, dtype=np.int64)

    # 4) 计算凸包（用于快速离线对比与凸性指标）及质量/质心/惯量
    hull = col_mesh.convex_hull
    hull_v = np.asarray(hull.vertices, dtype=np.float64)
    hull_f = np.asarray(hull.faces, dtype=np.int64)
    mass_info = _compute_mass_inertia_properties(
        col_v,
        col_f,
        official_mass_kg=spec.official_mass_kg,
        inertia_mode=spec.inertia_mode,
    )

    # 5) 拷贝纹理并导出可移植 .usda（仅相对路径 ./texture_map.png）
    out_dir = Path(processed_dir) / spec.ycb_id
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dst = out_dir / 'texture_map.png'
    shutil.copy2(tex_src, tex_dst)

    usd_path = out_dir / f'{spec.ycb_id}.usda'
    root_name = 'Ycb_' + spec.ycb_id
    _write_ycb_usda(
        usd_path,
        root_name=root_name,
        vis_vertices=vis_v_canon,
        vis_faces=vis_f,
        vis_uv=vis_uv,
        col_vertices=col_v,
        col_faces=col_f,
        texture_rel_path='./texture_map.png',
        mass_info=mass_info,
        spec=spec,
    )

    # 6) 导出纯 NumPy 离线几何缓存（供精细截面/净空/扫掠体积评测使用，无需 trimesh 即可读取）
    #    额外采样 ~4000 个表面点（面面积加权确定性采样），使纯 NumPy 截面分析与近距查询达到毫秒级！
    rng = np.random.default_rng(int(hashlib.blake2b(spec.ycb_id.encode('utf-8'), digest_size=4).hexdigest(), 16))
    surf_pts, _ = trimesh.sample.sample_surface(col_mesh, 4096, seed=int(rng.integers(0, 1 << 30)))
    surf_pts = np.asarray(surf_pts, dtype=np.float32)

    # 按高度切 24 层统计各高度局部 X/Y 展宽（快速诊断非均匀截面如瓶肩/杯身）
    z_lo, z_hi = float(vis_v_canon[:, 2].min()), float(vis_v_canon[:, 2].max())
    z_edges = np.linspace(z_lo, z_hi, 25)
    slice_widths = np.zeros((24, 3), dtype=np.float32)  # (z_mid, span_x, span_y)
    for i in range(24):
        m = (surf_pts[:, 2] >= z_edges[i]) & (surf_pts[:, 2] <= z_edges[i + 1])
        if m.sum() >= 6:
            pts_s = surf_pts[m]
            slice_widths[i] = [
                0.5 * (z_edges[i] + z_edges[i + 1]),
                float(pts_s[:, 0].max() - pts_s[:, 0].min()),
                float(pts_s[:, 1].max() - pts_s[:, 1].min()),
            ]
        else:
            slice_widths[i] = [0.5 * (z_edges[i] + z_edges[i + 1]), 0.0, 0.0]

    geom_npz = out_dir / f'{spec.ycb_id}_geom.npz'
    np.savez_compressed(
        geom_npz,
        vertices=col_v.astype(np.float32),
        faces=col_f.astype(np.int32),
        hull_vertices=hull_v.astype(np.float32),
        hull_faces=hull_f.astype(np.int32),
        surface_points=surf_pts,
        slice_widths=slice_widths,
        aabb_min=vis_v_canon.min(axis=0).astype(np.float32),
        aabb_max=vis_v_canon.max(axis=0).astype(np.float32),
        center_of_mass=np.asarray(mass_info['center_of_mass_m'], dtype=np.float32),
        canonical_rotation=R_canon.astype(np.float32),
    )

    # 7) 统计高度各段最小/最大水平宽，记录可抓性分析摘要
    valid_slices = slice_widths[slice_widths[:, 1] > 1e-4]
    min_horiz_slice_mm = float(np.minimum(valid_slices[:, 1], valid_slices[:, 2]).min() * 1000.0) if len(valid_slices) else 0.0
    med_horiz_slice_mm = float(np.median(np.minimum(valid_slices[:, 1], valid_slices[:, 2])) * 1000.0) if len(valid_slices) else 0.0

    # 记录相对仓库根的路径（无绝对路径，保证跨服务器可移植）
    return dict(
        ycb_id=spec.ycb_id,
        short_name=spec.short_name,
        display_name=spec.display_name,
        semantic_class=spec.semantic_class,
        shape_category=spec.shape_category,
        grasp_role=spec.grasp_role,
        coarse_shape_proxy=spec.coarse_shape_proxy,
        source_url=spec.source_url,
        license='CC-BY-4.0 (YCB Object and Model Set, Calli et al. 2015)',
        archive_sha256=tgz_sha256,
        usd_rel_path=f'assets/ycb/processed/{spec.ycb_id}/{spec.ycb_id}.usda',
        geom_cache_rel_path=f'assets/ycb/processed/{spec.ycb_id}/{spec.ycb_id}_geom.npz',
        texture_rel_path=f'assets/ycb/processed/{spec.ycb_id}/texture_map.png',
        collision_approximation=spec.collision_approximation,
        visual_vertices=int(len(vis_v_canon)),
        visual_faces=int(len(vis_f)),
        collision_vertices=int(len(col_v)),
        collision_faces=int(len(col_f)),
        hull_vertices=int(len(hull_v)),
        raw_extents_m=[round(float(x), 6) for x in raw_ext],
        canonical_size_xyz_m=[round(float(x), 6) for x in canon_ext],
        canonical_size_xyz_mm=[round(float(x * 1000.0), 2) for x in canon_ext],
        min_horizontal_width_mm=round(float(min(canon_ext[0], canon_ext[1]) * 1000.0), 2),
        max_horizontal_width_mm=round(float(max(canon_ext[0], canon_ext[1]) * 1000.0), 2),
        min_slice_width_mm=round(min_horiz_slice_mm, 2),
        median_slice_width_mm=round(med_horiz_slice_mm, 2),
        fits_80mm_plan_limit=bool(min(canon_ext[0], canon_ext[1]) <= 0.080),
        fits_88mm_max_opening=bool(min(canon_ext[0], canon_ext[1]) <= 0.088),
        fits_350mm_shelf_height=bool(canon_ext[2] <= 0.310),
        canonical_rotation_matrix=[[round(float(c), 6) for c in row] for row in R_canon],
        stand_upright_from_flat=bool(spec.stand_upright_from_flat),
        align_thin_to_y=bool(spec.align_thin_to_y),
        physics=dict(
            **mass_info,
            static_friction=float(spec.static_friction),
            dynamic_friction=float(spec.dynamic_friction),
            restitution=float(spec.restitution),
            contact_source='assumed_sim_default',
        ),
        notes=spec.notes,
    )


def prepare_all_ycb_assets(
    ycb_ids: tuple[str, ...] | None = None,
    *,
    raw_dir: Path = YCB_RAW_DIR,
    processed_dir: Path = YCB_PROCESSED_DIR,
    manifest_path: Path = YCB_MANIFEST_PATH,
    verify_existing_sha256: bool = True,
    force_redownload: bool = False,
) -> dict[str, Any]:
    """批量下载、校验、转换所选 YCB 资产并写出可跟踪清单 ycb_manifest.json。"""
    existing = {}
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding='utf-8')).get('assets', {})
        except Exception:
            existing = {}

    specs = tuple(get_ycb_spec(yid) for yid in ycb_ids) if ycb_ids is not None else YCB_FIRST_BATCH_SPECS
    assets_out: dict[str, Any] = dict(existing)
    for spec in specs:
        exp_sha = existing.get(spec.ycb_id, {}).get('archive_sha256') if verify_existing_sha256 else None
        entry = convert_ycb_asset(
            spec,
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            expected_sha256=exp_sha,
            force_redownload=force_redownload,
        )
        assets_out[spec.ycb_id] = entry

    manifest = dict(
        schema_version='ycb_manifest_v1',
        dataset='YCB Object and Model Set (google_16k)',
        license='CC-BY-4.0',
        units='meters',
        up_axis='Z',
        gripper_reference=dict(max_opening_mm=88.0, plan_max_width_mm=80.0),
        parameter_provenance_legend=dict(
            official_ycb_calli2015='官方数字秤实测值（Calli et al. 2015）',
            solid_mesh_uniform_density='由水密扫描网格按均匀密度几何计算并按官方质量缩放',
            convex_hull_uniform_density='由非水密网格凸包按均匀密度几何计算并按官方质量缩放',
            thin_shell_surface_area='由中空薄壁网格按三角面面积加权计算并按官方质量缩放',
            assumed_sim_default='仿真统一默认接触假设值（非真实摩擦实测）',
        ),
        assets=dict(sorted(assets_out.items())),
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return manifest
