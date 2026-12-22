"""轻量独立 Isaac/PhysX 碰撞体剖面核查工具（仅加载 025_mug.usda，启用 PhysX scene query，约 15 s）。

功能：
1. 以与仿真完全一致的 USD/PhysX 配置加载 `assets/ycb/processed/025_mug/025_mug.usda`（`convexDecomposition`）；
2. 开启 `enable_scene_query_support=True`，直接对实时烘焙的 PhysX 碰撞体执行 3 个 2D 剖面点探测：
   - 把手孔 U-Z 剖面（核查把手孔是否被凸分解封死、实际径向/垂向净空）
   - 杯腔 R-Z 轴向剖面（核查中空杯腔是否被封死）
   - z=+15 mm 水平横截面（核查杯壁、杯腔与外伸把手截面的实际碰撞体边界）
3. 直接用冻结平行手指实体 OBB（32.0 × 31.93 × 66.93 mm）执行 `overlap_box` 校验：
   - 试图穿入把手孔
   - 探入中空杯腔（杯沿夹持内指）
   - 预开口外捏把手（杯体外侧净空）
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from launch.experiments.exp04_batch1_diag.batch1_scenarios import (
    MUG_CANONICAL_BODY_CENTER_XY,
    MUG_CANONICAL_HANDLE_ANGLE_DEG,
)
from mobile_manipulator.config.launch_device import prepare_launch


def main() -> int:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description='Inspect actual cooked PhysX convexDecomposition collider of YCB 025_mug.')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'generated/experiments/exp04_batch1_diag')
    parser.add_argument('--render-gpu', type=int, default=0)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    prepare_launch(args)
    launcher = AppLauncher(args, width=320, height=240, window_width=320, window_height=240, multi_gpu=False)
    app = launcher.app

    try:
        import carb
        import omni.physx
        import isaaclab.sim as sim_utils
        from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext

        sim_cfg = SimulationCfg(
            dt=1.0 / 120.0,
            device=args.device,
            enable_scene_query_support=True,
            physx=PhysxCfg(enable_enhanced_determinism=True),
        )
        sim = SimulationContext(sim_cfg)

        # 加载 025_mug.usda 至原点上方 (0, 0, 0.50)（无地面干扰，仅验证刚体碰撞体本身）
        mug_usd = str(ROOT / 'assets/ycb/processed/025_mug/025_mug.usda')
        mug_pos = np.array([0.0, 0.0, 0.50], dtype=np.float64)
        cfg_mug = sim_utils.UsdFileCfg(usd_path=mug_usd)
        cfg_mug.func('/World/MugProbe', cfg_mug, translation=tuple(mug_pos.tolist()), orientation=(1.0, 0.0, 0.0, 0.0))

        # 关闭重力，使杯体严格停留在 canonical 位姿 (0, 0, 0.50)
        from pxr import UsdPhysics
        stage = sim.stage
        prim = stage.GetPrimAtPath('/World/MugProbe')
        if prim.IsValid():
            phys_api = UsdPhysics.RigidBodyAPI.Apply(prim)
            phys_api.CreateKinematicEnabledAttr(True)

        sim.reset()
        for _ in range(3):
            sim.step(render=False)

        sq = omni.physx.get_physx_scene_query_interface()

        cx, cy = MUG_CANONICAL_BODY_CENTER_XY
        body_c_w = mug_pos + np.array([cx, cy, 0.0], dtype=np.float64)
        th = math.radians(MUG_CANONICAL_HANDLE_ANGLE_DEG)
        h_dir_w = np.array([math.cos(th), math.sin(th), 0.0], dtype=np.float64)
        h_tan_w = np.array([-h_dir_w[1], h_dir_w[0], 0.0], dtype=np.float64)
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        def _hit_is_mug(hit) -> bool:
            if isinstance(hit, dict):
                s = str(hit.get('collision', '') or hit.get('rigidBody', '') or hit.get('rigid_body', ''))
            else:
                s = str(getattr(hit, 'collision', '') or getattr(hit, 'rigid_body', '') or getattr(hit, 'rigidBody', ''))
            return 'MugProbe' in s

        def _sphere_hit(pt_w: np.ndarray, radius_m: float = 0.0008) -> bool:
            found = [False]

            def _cb(hit):
                if _hit_is_mug(hit):
                    found[0] = True
                    return False
                return True

            sq.overlap_sphere(float(radius_m), carb.Float3(float(pt_w[0]), float(pt_w[1]), float(pt_w[2])), _cb, False)
            return bool(found[0])

        def _box_hit(center_w: np.ndarray, half_ext: tuple[float, float, float], quat_xyzw: tuple[float, float, float, float]) -> bool:
            found = [False]

            def _cb(hit):
                if _hit_is_mug(hit):
                    found[0] = True
                    return False
                return True

            sq.overlap_box(
                carb.Float3(float(half_ext[0]), float(half_ext[1]), float(half_ext[2])),
                carb.Float3(float(center_w[0]), float(center_w[1]), float(center_w[2])),
                carb.Float4(float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2]), float(quat_xyzw[3])),
                _cb,
                False,
            )
            return bool(found[0])

        # 自检
        test_wall = body_c_w + 0.040 * (-h_dir_w) + 0.015 * z_axis
        test_air = body_c_w + 0.12 * z_axis
        wall_hit = _sphere_hit(test_wall, 0.002)
        air_hit = _sphere_hit(test_air, 0.002)
        api_ok = bool(wall_hit and not air_hit)
        print(f'[MUG PHYSX PROBE] api_ok={api_ok} (wall_hit={wall_hit}, air_hit={air_hit})', flush=True)

        # 3 个 2D 高密度剖面扫描（1.0–2.0 mm 步进）
        u_grid = np.linspace(0.025, 0.078, 54)
        z_grid = np.linspace(-0.042, 0.042, 43)
        handle_uz = np.zeros((len(z_grid), len(u_grid)), dtype=np.uint8)
        for iz, zv in enumerate(z_grid):
            for iu, uv in enumerate(u_grid):
                if _sphere_hit(body_c_w + uv * h_dir_w + zv * z_axis, 0.0008):
                    handle_uz[iz, iu] = 1

        r_grid = np.linspace(-0.048, 0.048, 49)
        cavity_rz = np.zeros((len(z_grid), len(r_grid)), dtype=np.uint8)
        for iz, zv in enumerate(z_grid):
            for ir, rv in enumerate(r_grid):
                if _sphere_hit(body_c_w + rv * h_tan_w + zv * z_axis, 0.0008):
                    cavity_rz[iz, ir] = 1

        u_xy = np.linspace(-0.050, 0.076, 64)
        w_xy = np.linspace(-0.050, 0.050, 51)
        slice_xy = np.zeros((len(w_xy), len(u_xy)), dtype=np.uint8)
        for iw, wv in enumerate(w_xy):
            for iu, uv in enumerate(u_xy):
                if _sphere_hit(body_c_w + uv * h_dir_w + wv * h_tan_w + 0.015 * z_axis, 0.0008):
                    slice_xy[iw, iu] = 1

        # 统计把手孔与杯腔在真实 PhysX 烘焙凸分解中的实际净空
        du_mm = float((u_grid[1] - u_grid[0]) * 1000.0)
        dz_mm = float((z_grid[1] - z_grid[0]) * 1000.0)
        hole_z_mask = (z_grid >= -0.015) & (z_grid <= 0.015)
        hole_u_mask = (u_grid >= 0.043) & (u_grid <= 0.060)
        hole_free_ratio = float((handle_uz[np.ix_(hole_z_mask, hole_u_mask)] == 0).mean())

        max_hole_gap_mm = 0.0
        hole_open_rows = 0
        for iz in np.nonzero((z_grid >= -0.022) & (z_grid <= 0.022))[0]:
            row = handle_uz[iz]
            u_idx = np.nonzero(u_grid >= 0.036)[0]
            hit_u = u_idx[row[u_idx] == 1]
            if len(hit_u) >= 2:
                gaps = np.diff(hit_u) - 1
                if gaps.max() >= 2:
                    hole_open_rows += 1
                    max_hole_gap_mm = max(max_hole_gap_mm, float(gaps.max()) * du_mm)
        hole_height_mm = round(hole_open_rows * dz_mm, 1)

        cav_z_mask = (z_grid >= 0.000) & (z_grid <= 0.035)
        cav_r_mask = (r_grid >= -0.030) & (r_grid <= 0.030)
        cavity_free_ratio = float((cavity_rz[np.ix_(cav_z_mask, cav_r_mask)] == 0).mean())
        iz15 = int(np.argmin(np.abs(z_grid - 0.015)))
        row_c = cavity_rz[iz15]
        mid_r = np.nonzero(np.abs(r_grid) <= 0.038)[0]
        dr_mm = float((r_grid[1] - r_grid[0]) * 1000.0)
        # 找 r=0 附近最大连续 0 区间
        best_run = 0
        cur_run = 0
        for idx_r in mid_r:
            if row_c[idx_r] == 0:
                cur_run += 1
                best_run = max(best_run, cur_run)
            else:
                cur_run = 0
        cavity_open_diam_mm = round(best_run * dr_mm, 2)

        # 直接用冻结平行手指实体 OBB（半尺寸 16.0 × 15.965 × 33.465 mm）执行 PhysX overlap_box 验证
        # 把手指轴对齐到 (h_dir_w, h_tan_w, z_axis)：绕 Z 旋转 th
        qz_half = 0.5 * th
        q_mug_frame = (0.0, 0.0, math.sin(qz_half), math.cos(qz_half))  # xyzw
        finger_half = (0.0160, 0.015965, 0.033465)  # X_finger=32mm, Y_finger=31.93mm, Z_finger=66.93mm

        # 测试 1：手指企图水平穿入把手孔中心 (u=52mm, w=0, z=0)（手指长轴沿 W 穿孔，32x31.9mm 截面在 U-Z 平面）
        finger_in_hole_hits = _box_hit(body_c_w + 0.052 * h_dir_w, (0.015965, 0.033465, 0.0160), q_mug_frame)
        # 测试 2：手指垂直伸入中空杯腔 (u=-10mm, w=0, z=+25mm -> 底端到 z=-8.5mm，杯沿夹持内指位置)
        finger_in_cavity_hits = _box_hit(body_c_w - 0.010 * h_dir_w + 0.032 * z_axis, finger_half, q_mug_frame)
        # 测试 3：外捏把手预开口双指 (u=66mm, w=+-38mm, z=+15mm -> 对应 pre_open=44mm 外侧)
        finger_ext_hdl_pos_hits = _box_hit(body_c_w + 0.068 * h_dir_w + 0.038 * h_tan_w + 0.015 * z_axis, (0.0160, 0.015965, 0.033465), q_mug_frame)
        finger_ext_hdl_neg_hits = _box_hit(body_c_w + 0.068 * h_dir_w - 0.038 * h_tan_w + 0.015 * z_axis, (0.0160, 0.015965, 0.033465), q_mug_frame)

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        slices_npz = out_dir / 'mug_physx_collider_slices.npz'
        np.savez_compressed(
            slices_npz,
            u_grid=u_grid, z_grid=z_grid, handle_uz=handle_uz,
            r_grid=r_grid, cavity_rz=cavity_rz,
            u_xy=u_xy, w_xy=w_xy, slice_xy=slice_xy,
            body_c_w=body_c_w, h_dir_w=h_dir_w, h_tan_w=h_tan_w,
        )

        summary = dict(
            api_self_check_ok=api_ok,
            handle_uz_hit_cells=int(handle_uz.sum()),
            cavity_rz_hit_cells=int(cavity_rz.sum()),
            slice_xy_hit_cells=int(slice_xy.sum()),
            handle_hole_free_ratio_in_core=round(hole_free_ratio, 4),
            handle_hole_physx_max_radial_gap_mm=round(max_hole_gap_mm, 2),
            handle_hole_physx_open_height_mm=hole_height_mm,
            handle_hole_sealed_by_physx=bool(max_hole_gap_mm < 5.0),
            finger_cross_section_mm=[32.0, 31.93],
            finger_can_enter_handle_hole=bool(max_hole_gap_mm > 32.0),
            cup_cavity_free_ratio_upper=round(cavity_free_ratio, 4),
            cup_cavity_physx_open_diam_at_z15_mm=cavity_open_diam_mm,
            cup_cavity_sealed_by_physx=bool(cavity_free_ratio < 0.5),
            finger_can_enter_cup_cavity=bool(cavity_open_diam_mm > 34.0),
            physx_overlap_box_checks=dict(
                finger_through_handle_hole_collides=bool(finger_in_hole_hits),
                finger_inside_cup_cavity_collides=bool(finger_in_cavity_hits),
                ext_handle_preopen_pos_finger_collides=bool(finger_ext_hdl_pos_hits),
                ext_handle_preopen_neg_finger_collides=bool(finger_ext_hdl_neg_hits),
            ),
            slices_npz=str(slices_npz),
        )
        out_json = out_dir / 'mug_physx_collider_audit.json'
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print('[DONE] Mug PhysX Collider Audit:', json.dumps(summary, ensure_ascii=False), flush=True)
    finally:
        app.close()
    import os
    os._exit(0)


if __name__ == '__main__':
    raise SystemExit(main())
