"""任务 3D.3：零 Isaac Sim 依赖的独立三维交互式 HTML 可视化工具。

特性：
1. 生成单个可直接用浏览器打开的交互式 HTML（WebGL 3D 旋转/缩放/平移，支持共用本地 `plotly.min.js` 或内联/CDN）；
2. 完整图层切换：
   - 原始/融合场景点云、高分辨率目标点云、非目标动态障碍点云；
   - 桌面/货架等已知静态结构（3D 半透明盒体）；
   - 腕部相机位姿与真实视锥（按内参 K 与图像宽高计算）；
   - 机器人底盘位姿（base_footprint 外包框 + 朝向箭头）与机械臂基座位置；
   - 局部 3D 占据栅格体素（已知空闲 / 目标占用 / 动态障碍 / 静态结构 / 未知空间独立开关）；
   - 多抓取候选总览（按状态/评分着色、带接近方向线段）；
   - 单个选中抓姿的真实冻结尺寸平行夹爪（左/右 32.0×31.93×66.93 mm 夹指实体、xarm_link6+D435 掌部盒体、
     预抓取回退线框、抓取局部坐标轴 X/Y闭合/Z接近、夹持内腔盒、左右接触点与法向量、碰撞警示与拒绝原因面板）；
3. 交互式筛选：按方法、最小原始分、接近方向（顶抓/斜抓/水平侧抓）、评估/失败阶段与候选 ID 即时筛选与检视。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from mobile_manipulator.perception.compound_geom_eval import FINGER_BOX_HALF_XYZ_M
from mobile_manipulator.perception.grasp_candidate_store import (
    BasePoseEvaluationRecord,
    GraspCandidateIntrinsicRecord,
)
from mobile_manipulator.perception.multiview_fusion import (
    VOXEL_FREE,
    VOXEL_OCC_OBSTACLE,
    VOXEL_OCC_TARGET,
    VOXEL_UNKNOWN,
)
from mobile_manipulator.perception.observed_grasp_candidates import (
    LINK6_COLLIDER_CENTER,
    LINK6_COLLIDER_HALF,
    LINK6_COLLIDER_LOCAL_MAX,
)
from mobile_manipulator.perception.unified_local_env import (
    VOXEL_OCC_STATIC,
    UnifiedLocalEnvironment,
)
from mobile_manipulator.tasks.grasp_executor_6dof import (
    PARALLEL_FINGER_CENTER_Z_M,
)


def _subsample_pts(pts: np.ndarray, max_n: int) -> list[list[float]]:
    if pts is None or len(pts) == 0:
        return []
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    if len(arr) > int(max_n):
        idx = np.linspace(0, len(arr) - 1, int(max_n), dtype=np.int64)
        arr = arr[idx]
    return [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in arr]


def _camera_frustum_segments(
    K: np.ndarray,
    T_world_optical: np.ndarray,
    img_hw: tuple[int, int],
    depth_m: float = 0.22,
) -> list[list[float]]:
    """返回相机视锥 8 条边的世界坐标线段起点/终点列表（供 JS 快速绘制）。"""
    H, W = int(img_hw[0]), int(img_hw[1])
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    corners_px = [(0, 0), (W - 1, 0), (W - 1, H - 1), (0, H - 1)]
    corners_opt = np.array(
        [[(u - cx) * depth_m / fx, (v - cy) * depth_m / fy, depth_m] for u, v in corners_px],
        dtype=np.float64,
    )
    R = T_world_optical[:3, :3]
    t = T_world_optical[:3, 3]
    cw = corners_opt @ R.T + t[None, :]
    pts = [t] + [cw[i] for i in range(4)]
    return [[round(float(v), 4) for v in p] for p in pts]


def build_scene_viewer_payload(
    env: UnifiedLocalEnvironment,
    candidates: Sequence[GraspCandidateIntrinsicRecord],
    evaluations: Sequence[BasePoseEvaluationRecord] = (),
    *,
    title: str = 'Mobile Manipulator Grasp 3D Diagnostics',
    case_meta: dict[str, Any] | None = None,
    offline_gt_boxes: Sequence[dict[str, Any]] = (),
    max_target_pts: int = 6000,
    max_obs_pts: int = 6000,
    max_scene_pts: int = 8000,
    max_voxels_per_class: int = 2500,
) -> dict[str, Any]:
    """把 UnifiedLocalEnvironment + 候选记录打包为前端可渲染的轻量 JSON 载荷。"""
    t_pts_w = env.get_target_points(frame='world', resolution_m=None)
    o_pts_w = env.get_obstacle_points(frame='world', resolution_m=None, carve_free_space=True)
    s_pts_w = env.get_scene_points(frame='world', resolution_m=0.008, max_points=max_scene_pts)

    # 静态固定结构（桌板/货架板）
    static_boxes = []
    for idx, sh in enumerate(env.static_fixture_shapes):
        if 'local_min' not in sh or 'local_max' not in sh:
            continue
        lo = [round(float(v), 4) for v in sh['local_min']]
        hi = [round(float(v), 4) for v in sh['local_max']]
        static_boxes.append(dict(
            name=str(sh.get('path', f'fixture_{idx}')).split('/')[-3] if '/' in str(sh.get('path', '')) else f'fixture_{idx}',
            path=str(sh.get('path', '')),
            lo=lo,
            hi=hi,
        ))

    # 相机视锥与位姿
    cameras = []
    for vr in env.view_records:
        frust = _camera_frustum_segments(vr.K, vr.T_world_optical, vr.depth_m.shape, depth_m=0.18)
        cameras.append(dict(
            view_name=vr.view_name,
            base_pose_w=[round(float(v), 4) for v in vr.base_pose_w],
            frustum_pts=frust,  # [cam_origin, tl, tr, br, bl]
        ))

    # 机器人底盘与机械臂基座位置（arm base 相对 base_footprint: x=+0.17m, z=+0.275m）
    base_poses = []
    seen_bp = set()
    for vr in env.view_records:
        bp = tuple(round(float(v), 4) for v in vr.base_pose_w)
        if bp in seen_bp:
            continue
        seen_bp.add(bp)
        bx, by, byaw = bp
        arm_x = bx + 0.17 * math.cos(byaw)
        arm_y = by + 0.17 * math.sin(byaw)
        base_poses.append(dict(
            base_pose_w=[bx, by, byaw],
            arm_base_w=[round(arm_x, 4), round(arm_y, 4), 0.275],
            view_name=vr.view_name,
        ))
    if not base_poses:
        bx, by, byaw = env.latest_base_pose_w
        base_poses.append(dict(
            base_pose_w=[round(bx, 4), round(by, 4), round(byaw, 4)],
            arm_base_w=[round(bx + 0.17 * math.cos(byaw), 4), round(by + 0.17 * math.sin(byaw), 4), 0.275],
            view_name='latest',
        ))

    # 局部 3D 占据体素抽样（严格按五类分开）
    voxels_by_class: dict[str, list[list[float]]] = {
        'unknown': [],
        'free': [],
        'occ_target': [],
        'occ_dyn_obs': [],
        'occ_static': [],
    }
    if env.local_grid is not None:
        st = env.local_grid.detailed_state_grid().ravel()
        centers_t = env.local_grid.voxel_centers_task()
        centers_w = env.task_frame.task_to_world_points(centers_t)
        # 仅保留工作高度区间内体素以免遮挡视线
        z_ok = (centers_w[:, 2] >= env.floor_z_m - 0.02) & (centers_w[:, 2] <= env.floor_z_m + env.shelf_clearance_m + 0.05)
        for cname, code, cap in (
            ('unknown', VOXEL_UNKNOWN, min(max_voxels_per_class, 1600)),
            ('free', VOXEL_FREE, min(max_voxels_per_class, 1200)),
            ('occ_target', VOXEL_OCC_TARGET, max_voxels_per_class),
            ('occ_dyn_obs', VOXEL_OCC_OBSTACLE, max_voxels_per_class),
            ('occ_static', VOXEL_OCC_STATIC, min(max_voxels_per_class, 1500)),
        ):
            m = z_ok & (st == code)
            if m.any():
                voxels_by_class[cname] = _subsample_pts(centers_w[m], cap)

    # 聚合每个候选对应的评估记录
    evals_by_cid: dict[str, list[dict[str, Any]]] = {}
    for ev in evaluations:
        evals_by_cid.setdefault(ev.candidate_id, []).append(dict(
            base_pose_key=ev.base_pose_key,
            base_pose_w=ev.base_pose_w,
            planner_name=ev.planner_name,
            eval_status=ev.eval_status,
            failure_stage=ev.failure_stage,
            reject_reason=ev.reject_reason,
            ik_feasible=ev.ik_feasible,
            flipped_180=ev.flipped_180,
            min_joint_margin_deg=ev.min_joint_margin_deg,
            pregrasp_clearance_m=ev.pregrasp_clearance_m,
            approach_clearance_m=ev.approach_clearance_m,
            extract_clearance_m=ev.extract_clearance_m,
            physx_executed=ev.physx_executed,
            physx_outcome=ev.physx_outcome,
            plan_time_ms=ev.plan_time_ms,
        ))

    # 候选列表
    cands_out = []
    for rec in candidates:
        evs = evals_by_cid.get(rec.candidate_id, [])
        # 优先显示物理结果，其次规划通过，其次站位失败，否则 intrinsic 状态
        status = rec.intrinsic_status if rec.intrinsic_status != 'feasible' else 'unplanned'
        primary_reason = '; '.join(rec.intrinsic_reject_reasons) if rec.intrinsic_reject_reasons else ''
        priority_order = {
            'physx_pass': 7,
            'physx_fail': 6,
            'planned_ok': 5,
            'base_path_blocked': 4,
            'base_ik_unreachable': 3,
            'obs_uncertain': 2,
            'intrinsic_geom_infeasible': 1,
            'unplanned': 0,
        }
        best_ev = None
        for ev in evs:
            if best_ev is None or priority_order.get(ev['eval_status'], 0) > priority_order.get(best_ev['eval_status'], 0):
                best_ev = ev
        if best_ev is not None:
            status = best_ev['eval_status']
            if best_ev['reject_reason']:
                primary_reason = best_ev['reject_reason']

        app = np.asarray(rec.approach_dir_w, dtype=np.float64)
        pitch_deg = round(math.degrees(math.acos(float(np.clip(-app[2], -1.0, 1.0)))), 1)
        if pitch_deg < 35.0:
            dir_bucket = 'top_down'
        elif pitch_deg < 65.0:
            dir_bucket = 'oblique'
        else:
            dir_bucket = 'horizontal'

        cands_out.append(dict(
            candidate_id=rec.candidate_id,
            method=rec.method,
            source_subbranch=rec.source_subbranch,
            is_offline_probe=bool(rec.is_offline_probe),
            raw_score=rec.raw_score,
            raw_rank=rec.raw_rank,
            grasp_center_w=rec.grasp_center_w,
            approach_dir_w=rec.approach_dir_w,
            closing_dir_w=rec.closing_dir_w,
            rotation_w_3x3=rec.rotation_w_3x3,
            grasp_width_m=rec.grasp_width_m,
            pregrasp_opening_m=rec.pregrasp_opening_m,
            tcp_offset_z_m=rec.tcp_offset_z_m,
            pregrasp_backoff_m=rec.pregrasp_backoff_m,
            allowed_flips=rec.allowed_flips,
            intrinsic_status=rec.intrinsic_status,
            intrinsic_reject_reasons=rec.intrinsic_reject_reasons,
            primary_status=status,
            primary_reason=primary_reason,
            pitch_from_down_deg=pitch_deg,
            dir_bucket=dir_bucket,
            online_diagnostics=rec.online_diagnostics,
            offline_gt_diagnostics=rec.offline_gt_diagnostics,
            evaluations=evs,
        ))

    gripper_geom = dict(
        palm_center=[round(float(v), 5) for v in LINK6_COLLIDER_CENTER],
        palm_half=[round(float(v), 5) for v in LINK6_COLLIDER_HALF],
        palm_front_z=round(float(LINK6_COLLIDER_LOCAL_MAX[2]), 5),
        finger_center_z=round(float(PARALLEL_FINGER_CENTER_Z_M), 5),
        finger_half=[round(float(v), 5) for v in FINGER_BOX_HALF_XYZ_M],
    )

    return dict(
        title=title,
        case_meta=dict(case_meta or {}),
        floor_z_m=round(float(env.floor_z_m), 4),
        shelf_front_edge_x=round(float(env.shelf_front_edge_x), 4),
        gripper_geom=gripper_geom,
        target_points_w=_subsample_pts(t_pts_w, max_target_pts),
        obstacle_points_w=_subsample_pts(o_pts_w, max_obs_pts),
        scene_points_w=_subsample_pts(s_pts_w, max_scene_pts),
        static_boxes=static_boxes,
        offline_gt_boxes=list(offline_gt_boxes),
        cameras=cameras,
        base_poses=base_poses,
        voxels=voxels_by_class,
        candidates=cands_out,
    )


def _resolve_plotly_script_tag(output_dir: Path, *, bundle_local_js: bool = True) -> str:
    """优先使用输出目录旁的本地 `plotly.min.js`（保证 100% 离线秒开），无 plotly 包时回退 CDN。"""
    if bundle_local_js:
        local_js = output_dir / 'plotly.min.js'
        if local_js.exists() and local_js.stat().st_size > 100_000:
            return '<script src="plotly.min.js"></script>'
        try:
            from plotly.offline import get_plotlyjs
            local_js.write_text(get_plotlyjs(), encoding='utf-8')
            return '<script src="plotly.min.js"></script>'
        except Exception:
            pass
    return '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>'


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__TITLE__</title>
__PLOTLY_SCRIPT__
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; display: flex; height: 100vh; overflow: hidden; }
  #sidebar { width: 360px; min-width: 320px; background: #1e293b; border-right: 1px solid #334155; padding: 12px 14px; overflow-y: auto; font-size: 13px; }
  #viewport { flex: 1; position: relative; }
  #plot { width: 100%; height: 100%; }
  h2 { margin: 0 0 8px 0; font-size: 15px; color: #38bdf8; }
  h3 { margin: 12px 0 6px 0; font-size: 13px; color: #94a3b8; border-bottom: 1px solid #334155; padding-bottom: 3px; }
  .row { display: flex; align-items: center; justify-content: space-between; margin: 4px 0; gap: 6px; }
  label { display: flex; align-items: center; gap: 5px; cursor: pointer; }
  select, input[type=range], input[type=number] { background: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 4px; padding: 3px 6px; font-size: 12px; width: 100%; }
  .chk-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 4px 8px; }
  .badge { display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }
  .st-physx_pass { background: #16a34a; color: #fff; }
  .st-physx_fail { background: #dc2626; color: #fff; }
  .st-planned_ok { background: #2563eb; color: #fff; }
  .st-base_ik_unreachable { background: #d97706; color: #fff; }
  .st-base_path_blocked { background: #ea580c; color: #fff; }
  .st-intrinsic_geom_infeasible { background: #7f1d1d; color: #fecaca; }
  .st-obs_uncertain { background: #7c3aed; color: #fff; }
  .st-unplanned { background: #475569; color: #e2e8f0; }
  #inspector { background: #0f172a; border: 1px solid #334155; border-radius: 6px; padding: 8px; margin-top: 8px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; line-height: 1.45; white-space: pre-wrap; max-height: 360px; overflow-y: auto; }
  .muted { color: #94a3b8; font-size: 11.5px; }
  .btn-row { display: flex; gap: 6px; margin-top: 6px; }
  button { background: #334155; color: #f8fafc; border: 1px solid #475569; border-radius: 4px; padding: 4px 8px; cursor: pointer; font-size: 12px; flex: 1; }
  button:hover { background: #475569; }
</style>
</head>
<body>
<div id="sidebar">
  <h2 id="title-hdr">Grasp 3D Diagnostics</h2>
  <div class="muted" id="meta-line"></div>

  <h3>图层开关 (Layers)</h3>
  <div class="chk-grid">
    <label><input type="checkbox" id="ly-target" checked />目标点云</label>
    <label><input type="checkbox" id="ly-obs" checked />动态障碍点云</label>
    <label><input type="checkbox" id="ly-scene" />融合场景点云</label>
    <label><input type="checkbox" id="ly-static" checked />桌/货架结构</label>
    <label><input type="checkbox" id="ly-cams" checked />相机与视锥</label>
    <label><input type="checkbox" id="ly-base" checked />底盘与臂基</label>
    <label><input type="checkbox" id="ly-vox-unk" />未知体素</label>
    <label><input type="checkbox" id="ly-vox-free" />已知空闲体素</label>
    <label><input type="checkbox" id="ly-vox-occ" />占用体素</label>
    <label><input type="checkbox" id="ly-all-grasps" checked />多候选总览</label>
    <label><input type="checkbox" id="ly-gripper" checked />单抓姿真实夹爪</label>
    <label><input type="checkbox" id="ly-pregrasp" checked />预抓取与夹腔</label>
  </div>

  <h3>候选筛选 (Filters)</h3>
  <div class="row"><span>方法</span><select id="f-method"></select></div>
  <div class="row"><span>阶段/状态</span><select id="f-status"></select></div>
  <div class="row"><span>接近方向</span>
    <select id="f-dir">
      <option value="ALL">全部方向</option>
      <option value="top_down">顶抓 (&lt;35°)</option>
      <option value="oblique">斜抓 (35°~65°)</option>
      <option value="horizontal">水平侧抓 (&gt;65°)</option>
    </select>
  </div>
  <div class="row"><span>最小原始分: <b id="f-score-val">-1.00</b></span></div>
  <input type="range" id="f-score" min="-1" max="1" step="0.02" value="-1" />
  <div class="row">
    <label><input type="checkbox" id="f-show-probes" checked />显示离线探针(独立标色)</label>
  </div>
  <div class="muted" id="filter-count"></div>

  <h3>单候选精细检视 (True-Size Gripper)</h3>
  <select id="cand-select"></select>
  <div class="btn-row">
    <button id="btn-prev">◀ 上一个</button>
    <button id="btn-next">下一个 ▶</button>
  </div>
  <div id="inspector">请选择候选查看详细几何与诊断指标...</div>
</div>
<div id="viewport"><div id="plot"></div></div>

<script>
const DATA = __PAYLOAD_JSON__;

const STATUS_COLORS = {
  physx_pass: '#22c55e',
  physx_fail: '#ef4444',
  planned_ok: '#3b82f6',
  base_ik_unreachable: '#f59e0b',
  base_path_blocked: '#f97316',
  intrinsic_geom_infeasible: '#991b1b',
  obs_uncertain: '#a855f7',
  unplanned: '#94a3b8',
};

function boxMeshTrace(cx, cy, cz, R, hx, hy, hz, color, opacity, name) {
  const signs = [
    [-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
    [-1,-1, 1],[1,-1, 1],[1,1, 1],[-1,1, 1]
  ];
  const vx=[], vy=[], vz=[];
  for (const s of signs) {
    const lx = s[0]*hx, ly = s[1]*hy, lz = s[2]*hz;
    vx.push(cx + R[0][0]*lx + R[0][1]*ly + R[0][2]*lz);
    vy.push(cy + R[1][0]*lx + R[1][1]*ly + R[1][2]*lz);
    vz.push(cz + R[2][0]*lx + R[2][1]*ly + R[2][2]*lz);
  }
  const I = [0,0,4,4,0,0,2,2,0,0,1,1];
  const J = [1,2,5,6,1,5,3,7,3,7,2,6];
  const K = [2,3,6,7,5,4,7,6,7,4,6,5];
  return {
    type: 'mesh3d', name, x: vx, y: vy, z: vz, i: I, j: J, k: K,
    color, opacity, flatshading: true, hoverinfo: 'name', showlegend: false
  };
}

function boxWireTrace(cx, cy, cz, R, hx, hy, hz, color, width, name, dash='solid') {
  const signs = [
    [-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
    [-1,-1, 1],[1,-1, 1],[1,1, 1],[-1,1, 1]
  ];
  const pts = signs.map(s => {
    const lx = s[0]*hx, ly = s[1]*hy, lz = s[2]*hz;
    return [
      cx + R[0][0]*lx + R[0][1]*ly + R[0][2]*lz,
      cy + R[1][0]*lx + R[1][1]*ly + R[1][2]*lz,
      cz + R[2][0]*lx + R[2][1]*ly + R[2][2]*lz
    ];
  });
  const edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
  const x=[], y=[], z=[];
  for (const [a,b] of edges) {
    x.push(pts[a][0], pts[b][0], null);
    y.push(pts[a][1], pts[b][1], null);
    z.push(pts[a][2], pts[b][2], null);
  }
  return {
    type: 'scatter3d', mode: 'lines', name, x, y, z,
    line: { color, width, dash }, hoverinfo: 'name', showlegend: false
  };
}

function matVec(R, v) {
  return [
    R[0][0]*v[0] + R[0][1]*v[1] + R[0][2]*v[2],
    R[1][0]*v[0] + R[1][1]*v[1] + R[1][2]*v[2],
    R[2][0]*v[0] + R[2][1]*v[1] + R[2][2]*v[2],
  ];
}
function addVec(a, b, s=1.0) { return [a[0]+s*b[0], a[1]+s*b[1], a[2]+s*b[2]]; }

function populateControls() {
  document.getElementById('title-hdr').textContent = DATA.title;
  const cm = DATA.case_meta || {};
  document.getElementById('meta-line').textContent =
    `Case: ${cm.case_id || '-'} | Views: ${cm.n_views || DATA.cameras.length} | Target pts: ${DATA.target_points_w.length} | Cands: ${DATA.candidates.length}`;

  const methods = ['ALL', ...Array.from(new Set(DATA.candidates.map(c => c.method))).sort()];
  const mSel = document.getElementById('f-method');
  methods.forEach(m => { const o = document.createElement('option'); o.value = m; o.textContent = m; mSel.appendChild(o); });

  const statuses = ['ALL', ...Array.from(new Set(DATA.candidates.map(c => c.primary_status))).sort()];
  const sSel = document.getElementById('f-status');
  statuses.forEach(s => { const o = document.createElement('option'); o.value = s; o.textContent = s; sSel.appendChild(o); });
}

let filteredCands = [];
function getFilteredCandidates() {
  const m = document.getElementById('f-method').value;
  const st = document.getElementById('f-status').value;
  const dir = document.getElementById('f-dir').value;
  const minS = parseFloat(document.getElementById('f-score').value);
  const showProbes = document.getElementById('f-show-probes').checked;
  return DATA.candidates.filter(c => {
    if (!showProbes && c.is_offline_probe) return false;
    if (m !== 'ALL' && c.method !== m) return false;
    if (st !== 'ALL' && c.primary_status !== st) return false;
    if (dir !== 'ALL' && c.dir_bucket !== dir) return false;
    if (minS > -0.99 && c.raw_score !== null && c.raw_score < minS) return false;
    return true;
  });
}

function updateCandDropdown(keepId) {
  filteredCands = getFilteredCandidates();
  document.getElementById('filter-count').textContent = `匹配候选: ${filteredCands.length} / ${DATA.candidates.length}`;
  const sel = document.getElementById('cand-select');
  sel.innerHTML = '';
  filteredCands.forEach((c, idx) => {
    const o = document.createElement('option');
    o.value = c.candidate_id;
    const sc = c.raw_score !== null ? c.raw_score.toFixed(3) : 'N/A';
    o.textContent = `[${idx+1}] ${c.method} #${c.raw_rank} | ${c.primary_status} | s=${sc} | ${c.pitch_from_down_deg}°`;
    sel.appendChild(o);
  });
  if (keepId && filteredCands.some(c => c.candidate_id === keepId)) {
    sel.value = keepId;
  } else if (filteredCands.length > 0) {
    sel.value = filteredCands[0].candidate_id;
  }
}

function renderInspector(c) {
  const box = document.getElementById('inspector');
  if (!c) { box.textContent = '当前筛选条件下无候选。'; return; }
  const od = c.online_diagnostics || {};
  const gd = c.offline_gt_diagnostics || {};
  let txt = `ID: ${c.candidate_id}\n`;
  txt += `Method: ${c.method} (${c.source_subbranch}) | OfflineProbe=${c.is_offline_probe}\n`;
  txt += `Status: ${c.primary_status} | Score=${c.raw_score} | Rank=#${c.raw_rank}\n`;
  txt += `Reason: ${c.primary_reason || 'ok'}\n`;
  txt += `Width: ${(c.grasp_width_m*1000).toFixed(1)} mm | PreOpen: ${(c.pregrasp_opening_m*1000).toFixed(1)} mm | TCP: ${(c.tcp_offset_z_m*1000).toFixed(1)} mm\n`;
  txt += `Pitch(from down): ${c.pitch_from_down_deg}° | Flips: ${JSON.stringify(c.allowed_flips)}\n`;
  txt += `Center(w): [${c.grasp_center_w.map(v=>v.toFixed(4)).join(', ')}]\n`;
  txt += `--- Online Diagnostics ---\n`;
  if (Object.keys(od).length > 0) {
    txt += `  EffClampDepth: ${od.effective_clamping_depth_mm} mm | ZSpan: ${od.cavity_target_z_span_mm} mm\n`;
    txt += `  Bilateral: ${od.has_bilateral_support} (L=${od.left_contact_points}pts/${od.left_contact_area_mm2}mm², R=${od.right_contact_points}pts/${od.right_contact_area_mm2}mm²)\n`;
    txt += `  LatOffset: ${od.lateral_center_offset_mm} mm | AntipodalErr: ${od.mean_antipodal_angle_err_deg}°\n`;
    txt += `  CavityPts: ${od.cavity_target_points} | Unknown(cav/app): ${od.cavity_unknown_ratio}/${od.approach_corridor_unknown_ratio}\n`;
    txt += `  PalmClr(tgt/obs): ${od.palm_vs_target_clearance_mm}/${od.palm_vs_obstacle_clearance_mm} mm | Ecc3D/XY: ${od.eccentricity_3d_mm}/${od.eccentricity_xy_mm} mm\n`;
    txt += `  TipAboveFloor: ${od.fingertip_above_floor_mm} mm | AppFingerHits(t/o): ${od.approach_finger_target_hits}/${od.approach_finger_obstacle_hits}\n`;
  } else {
    txt += `  (未计算)\n`;
  }
  if (Object.keys(gd).length > 0) {
    txt += `--- Offline GT Diagnostics (仅事后分析) ---\n`;
    txt += `  GT EffClampDepth: ${gd.effective_clamping_depth_mm} mm | Bilateral: ${gd.has_bilateral_support}\n`;
    txt += `  GT PalmClr: ${gd.gt_palm_vs_target_exact_clearance_mm} mm | GT EccXY: ${gd.eccentricity_xy_mm} mm\n`;
    txt += `  GT AppFingerTgtClr: ${gd.approach_min_finger_target_clearance_mm} mm | CloseObsHits: ${gd.closing_sweep_obstacle_hits}\n`;
  }
  if (c.evaluations && c.evaluations.length > 0) {
    txt += `--- Base-Pose Evaluations (${c.evaluations.length}) ---\n`;
    for (const ev of c.evaluations) {
      txt += `  [${ev.planner_name} @ ${ev.base_pose_key}] ${ev.eval_status} | IK=${ev.ik_feasible} | flip=${ev.flipped_180} | margin=${ev.min_joint_margin_deg}° | physx=${ev.physx_outcome || '-'}\n`;
    }
  }
  box.textContent = txt;
}

let savedCamera = null;
function redraw() {
  const traces = [];
  const I3 = [[1,0,0],[0,1,0],[0,0,1]];

  const mkPts = (arr, color, size, name, opacity=0.9) => {
    if (!arr || arr.length === 0) return null;
    return {
      type: 'scatter3d', mode: 'markers', name,
      x: arr.map(p=>p[0]), y: arr.map(p=>p[1]), z: arr.map(p=>p[2]),
      marker: { size, color, opacity }, hoverinfo: 'name'
    };
  };

  if (document.getElementById('ly-target').checked) {
    const tr = mkPts(DATA.target_points_w, '#38bdf8', 2.4, '目标高分辨率点云');
    if (tr) traces.push(tr);
  }
  if (document.getElementById('ly-obs').checked) {
    const tr = mkPts(DATA.obstacle_points_w, '#fb923c', 2.2, '非目标动态障碍点云');
    if (tr) traces.push(tr);
  }
  if (document.getElementById('ly-scene').checked) {
    const tr = mkPts(DATA.scene_points_w, '#64748b', 1.4, '融合场景点云', 0.45);
    if (tr) traces.push(tr);
  }
  if (document.getElementById('ly-static').checked) {
    for (const b of DATA.static_boxes) {
      const c = [(b.lo[0]+b.hi[0])/2, (b.lo[1]+b.hi[1])/2, (b.lo[2]+b.hi[2])/2];
      const h = [(b.hi[0]-b.lo[0])/2, (b.hi[1]-b.lo[1])/2, (b.hi[2]-b.lo[2])/2];
      traces.push(boxMeshTrace(c[0], c[1], c[2], I3, h[0], h[1], h[2], '#94a3b8', 0.16, `static:${b.name}`));
      traces.push(boxWireTrace(c[0], c[1], c[2], I3, h[0], h[1], h[2], '#64748b', 1.5, `wire:${b.name}`));
    }
  }
  if (document.getElementById('ly-cams').checked) {
    for (const cam of DATA.cameras) {
      const f = cam.frustum_pts;
      const edges = [[0,1],[0,2],[0,3],[0,4],[1,2],[2,3],[3,4],[4,1]];
      const x=[], y=[], z=[];
      for (const [a,b] of edges) {
        x.push(f[a][0], f[b][0], null);
        y.push(f[a][1], f[b][1], null);
        z.push(f[a][2], f[b][2], null);
      }
      traces.push({ type:'scatter3d', mode:'lines', name:`cam:${cam.view_name}`, x, y, z, line:{color:'#facc15', width:2.5}, showlegend:false });
      traces.push({ type:'scatter3d', mode:'markers+text', x:[f[0][0]], y:[f[0][1]], z:[f[0][2]], text:[cam.view_name], textposition:'top center', marker:{size:5, color:'#facc15'}, showlegend:false });
    }
  }
  if (document.getElementById('ly-base').checked) {
    for (const bp of DATA.base_poses) {
      const [bx, by, byaw] = bp.base_pose_w;
      const c = Math.cos(byaw), s = Math.sin(byaw);
      const Rz = [[c,-s,0],[s,c,0],[0,0,1]];
      traces.push(boxWireTrace(bx, by, 0.12, Rz, 0.23, 0.21, 0.10, '#a3e635', 3, `base:${bp.view_name}`));
      const ab = bp.arm_base_w;
      traces.push({ type:'scatter3d', mode:'markers+text', x:[ab[0]], y:[ab[1]], z:[ab[2]], text:['arm_base'], marker:{size:6, color:'#a3e635', symbol:'diamond'}, showlegend:false });
    }
  }
  if (document.getElementById('ly-vox-unk').checked) {
    const tr = mkPts(DATA.voxels.unknown, '#a855f7', 2.0, '未知体素', 0.22);
    if (tr) traces.push(tr);
  }
  if (document.getElementById('ly-vox-free').checked) {
    const tr = mkPts(DATA.voxels.free, '#4ade80', 1.6, '已知空闲体素', 0.16);
    if (tr) traces.push(tr);
  }
  if (document.getElementById('ly-vox-occ').checked) {
    const t1 = mkPts(DATA.voxels.occ_target, '#0ea5e9', 3.0, '目标占用体素', 0.45);
    const t2 = mkPts(DATA.voxels.occ_dyn_obs, '#f97316', 3.0, '动态障碍占用体素', 0.55);
    if (t1) traces.push(t1);
    if (t2) traces.push(t2);
  }

  // 多候选总览
  if (document.getElementById('ly-all-grasps').checked && filteredCands.length > 0) {
    const bySt = {};
    for (const c of filteredCands) {
      (bySt[c.primary_status] = bySt[c.primary_status] || []).push(c);
    }
    for (const [st, list] of Object.entries(bySt)) {
      const col = STATUS_COLORS[st] || '#cbd5e1';
      const lx=[], ly=[], lz=[], mx=[], my=[], mz=[], txt=[];
      for (const c of list) {
        const gc = c.grasp_center_w, app = c.approach_dir_w;
        const pBack = addVec(gc, app, -0.045);
        lx.push(pBack[0], gc[0], null);
        ly.push(pBack[1], gc[1], null);
        lz.push(pBack[2], gc[2], null);
        mx.push(gc[0]); my.push(gc[1]); mz.push(gc[2]);
        txt.push(`${c.candidate_id} (${c.method}, ${st}, s=${c.raw_score})`);
      }
      traces.push({ type:'scatter3d', mode:'lines', name:`${st} (${list.length})`, x:lx, y:ly, z:lz, line:{color:col, width:2.5} });
      traces.push({ type:'scatter3d', mode:'markers', name:`${st}_pts`, x:mx, y:my, z:mz, text:txt, hoverinfo:'text', marker:{size:3.5, color:col}, showlegend:false });
    }
  }

  // 选中单抓姿真实尺寸夹爪 + 预抓取 + 坐标轴 + 夹持区 + 接触点
  const selId = document.getElementById('cand-select').value;
  const selCand = filteredCands.find(c => c.candidate_id === selId) || null;
  renderInspector(selCand);

  if (selCand && document.getElementById('ly-gripper').checked) {
    const gg = DATA.gripper_geom;
    const R = selCand.rotation_w_3x3;
    const app = selCand.approach_dir_w;
    const gc = selCand.grasp_center_w;
    const eef = addVec(gc, app, -selCand.tcp_offset_z_m);
    const open = selCand.pregrasp_opening_m;
    const fh = gg.finger_half;
    const yOff = 0.5 * open + fh[1];

    const cCol = (selCand.primary_status === 'physx_pass' || selCand.primary_status === 'planned_ok') ? '#22c55e'
               : (selCand.primary_status.includes('infeasible') || selCand.primary_status === 'physx_fail') ? '#ef4444' : '#38bdf8';

    // 掌部 + D435 实体盒
    const pC = addVec(eef, matVec(R, gg.palm_center));
    traces.push(boxMeshTrace(pC[0], pC[1], pC[2], R, gg.palm_half[0], gg.palm_half[1], gg.palm_half[2], '#64748b', 0.55, 'palm+D435'));
    traces.push(boxWireTrace(pC[0], pC[1], pC[2], R, gg.palm_half[0], gg.palm_half[1], gg.palm_half[2], '#e2e8f0', 2, 'palm_wire'));

    // 左/右真实厚指（预开口）
    const lC = addVec(eef, matVec(R, [0, +yOff, gg.finger_center_z]));
    const rC = addVec(eef, matVec(R, [0, -yOff, gg.finger_center_z]));
    traces.push(boxMeshTrace(lC[0], lC[1], lC[2], R, fh[0], fh[1], fh[2], cCol, 0.72, 'left_finger(preopen)'));
    traces.push(boxMeshTrace(rC[0], rC[1], rC[2], R, fh[0], fh[1], fh[2], cCol, 0.72, 'right_finger(preopen)'));
    traces.push(boxWireTrace(lC[0], lC[1], lC[2], R, fh[0], fh[1], fh[2], '#ffffff', 2, 'lf_wire'));
    traces.push(boxWireTrace(rC[0], rC[1], rC[2], R, fh[0], fh[1], fh[2], '#ffffff', 2, 'rf_wire'));

    // 抓取坐标轴（红 X，绿 Y=闭合，蓝 Z=接近）
    const axLen = 0.06;
    const xEnd = addVec(gc, [R[0][0], R[1][0], R[2][0]], axLen);
    const yEnd = addVec(gc, [R[0][1], R[1][1], R[2][1]], axLen);
    const zEnd = addVec(gc, [R[0][2], R[1][2], R[2][2]], axLen);
    traces.push({ type:'scatter3d', mode:'lines', name:'axis_X', x:[gc[0],xEnd[0]], y:[gc[1],xEnd[1]], z:[gc[2],xEnd[2]], line:{color:'#ef4444', width:5}, showlegend:false });
    traces.push({ type:'scatter3d', mode:'lines', name:'axis_Y_closing', x:[gc[0],yEnd[0]], y:[gc[1],yEnd[1]], z:[gc[2],yEnd[2]], line:{color:'#22c55e', width:5}, showlegend:false });
    traces.push({ type:'scatter3d', mode:'lines', name:'axis_Z_approach', x:[gc[0],zEnd[0]], y:[gc[1],zEnd[1]], z:[gc[2],zEnd[2]], line:{color:'#3b82f6', width:5}, showlegend:false });

    if (document.getElementById('ly-pregrasp').checked) {
      // 预抓取回退位姿线框
      const eefPre = addVec(eef, app, -selCand.pregrasp_backoff_m);
      const lPre = addVec(eefPre, matVec(R, [0, +yOff, gg.finger_center_z]));
      const rPre = addVec(eefPre, matVec(R, [0, -yOff, gg.finger_center_z]));
      traces.push(boxWireTrace(lPre[0], lPre[1], lPre[2], R, fh[0], fh[1], fh[2], '#fde047', 2, 'pregrasp_lf', 'dash'));
      traces.push(boxWireTrace(rPre[0], rPre[1], rPre[2], R, fh[0], fh[1], fh[2], '#fde047', 2, 'pregrasp_rf', 'dash'));

      // 夹持内腔线框
      const zMinC = gg.palm_front_z, zMaxC = gg.finger_center_z + fh[2];
      const cavC = addVec(eef, matVec(R, [0, 0, 0.5*(zMinC+zMaxC)]));
      traces.push(boxWireTrace(cavC[0], cavC[1], cavC[2], R, fh[0], 0.5*open, 0.5*(zMaxC-zMinC), '#22d3ee', 2.5, 'clamping_cavity'));

      // 左右接触点与局部法向量（优先显示在线估计，否则显示离线 GT）
      const diag = (selCand.online_diagnostics && selCand.online_diagnostics.left_contact_pos_w) ? selCand.online_diagnostics : (selCand.offline_gt_diagnostics || {});
      const cPts = [];
      if (diag.left_contact_pos_w) cPts.push(['L_contact', diag.left_contact_pos_w, diag.left_normal_w]);
      if (diag.right_contact_pos_w) cPts.push(['R_contact', diag.right_contact_pos_w, diag.right_normal_w]);
      if (cPts.length > 0) {
        traces.push({
          type:'scatter3d', mode:'markers+text', name:'contacts',
          x: cPts.map(p=>p[1][0]), y: cPts.map(p=>p[1][1]), z: cPts.map(p=>p[1][2]),
          text: cPts.map(p=>p[0]), marker:{size:6, color:'#f43f5e', symbol:'diamond'}, showlegend:false
        });
        const nx=[], ny=[], nz=[];
        for (const [, p, n] of cPts) {
          if (n) {
            const p2 = addVec(p, n, 0.03);
            nx.push(p[0], p2[0], null); ny.push(p[1], p2[1], null); nz.push(p[2], p2[2], null);
          }
        }
        if (nx.length > 0) {
          traces.push({ type:'scatter3d', mode:'lines', name:'contact_normals', x:nx, y:ny, z:nz, line:{color:'#f43f5e', width:4}, showlegend:false });
        }
      }
    }
  }

  const layout = {
    paper_bgcolor: '#0f172a', plot_bgcolor: '#0f172a',
    margin: { l: 0, r: 0, t: 0, b: 0 },
    legend: { x: 0.01, y: 0.99, bgcolor: 'rgba(15,23,42,0.7)', font: { color: '#e2e8f0', size: 11 } },
    scene: {
      aspectmode: 'data',
      xaxis: { title: 'X (m)', gridcolor: '#334155', zerolinecolor: '#475569', color: '#cbd5e1' },
      yaxis: { title: 'Y (m)', gridcolor: '#334155', zerolinecolor: '#475569', color: '#cbd5e1' },
      zaxis: { title: 'Z (m)', gridcolor: '#334155', zerolinecolor: '#475569', color: '#cbd5e1' },
      camera: savedCamera || { eye: { x: -1.4, y: -1.1, z: 0.9 } }
    }
  };

  const div = document.getElementById('plot');
  if (div && div._fullLayout && div._fullLayout.scene && div._fullLayout.scene._scene) {
    try { savedCamera = div._fullLayout.scene._scene.getCamera(); } catch(e) {}
  }
  Plotly.react(div, traces, layout, { responsive: true });
}

populateControls();
updateCandDropdown(null);
redraw();

['ly-target','ly-obs','ly-scene','ly-static','ly-cams','ly-base','ly-vox-unk','ly-vox-free','ly-vox-occ','ly-all-grasps','ly-gripper','ly-pregrasp'].forEach(id => {
  document.getElementById(id).addEventListener('change', redraw);
});
['f-method','f-status','f-dir','f-show-probes'].forEach(id => {
  document.getElementById(id).addEventListener('change', () => {
    const cur = document.getElementById('cand-select').value;
    updateCandDropdown(cur);
    redraw();
  });
});
document.getElementById('f-score').addEventListener('input', (e) => {
  document.getElementById('f-score-val').textContent = parseFloat(e.target.value).toFixed(2);
  const cur = document.getElementById('cand-select').value;
  updateCandDropdown(cur);
  redraw();
});
document.getElementById('cand-select').addEventListener('change', redraw);
document.getElementById('btn-prev').addEventListener('click', () => {
  const sel = document.getElementById('cand-select');
  if (sel.options.length === 0) return;
  sel.selectedIndex = (sel.selectedIndex - 1 + sel.options.length) % sel.options.length;
  redraw();
});
document.getElementById('btn-next').addEventListener('click', () => {
  const sel = document.getElementById('cand-select');
  if (sel.options.length === 0) return;
  sel.selectedIndex = (sel.selectedIndex + 1) % sel.options.length;
  redraw();
});
</script>
</body>
</html>
"""


def write_interactive_grasp_viewer_html(
    output_html_path: str | Path,
    payload: dict[str, Any],
    *,
    bundle_local_js: bool = True,
) -> Path:
    """将载荷导出为可直接在浏览器打开的独立三维交互式 HTML 文件。"""
    out_p = Path(output_html_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    script_tag = _resolve_plotly_script_tag(out_p.parent, bundle_local_js=bundle_local_js)
    html = (
        _HTML_TEMPLATE
        .replace('__TITLE__', str(payload.get('title', 'Grasp 3D Diagnostics')))
        .replace('__PLOTLY_SCRIPT__', script_tag)
        .replace('__PAYLOAD_JSON__', json.dumps(payload, ensure_ascii=False))
    )
    out_p.write_text(html, encoding='utf-8')
    return out_p
