"""零 Isaac / 零 ROS / 零 Matplotlib 依赖的实机相机光学系点云离线可视化工具。

仅使用 Python 标准库与 NumPy，为实机回放帧生成：
1. 标准彩色 PLY 点云文件（`camera_color_optical_frame`，单位米，可直接用 CloudCompare / MeshLab / Open3D 打开）；
2. 独立离线交互式 WebGL 3D HTML 视图（复用本地 `plotly.min.js`，含 RGB / 深度双着色切换、相机光学三轴与视锥、
   嵌入 RGB/深度预览 PNG、完整元数据与下游接口缺口面板）；
3. 独立无损 RGB PNG 与有效深度伪彩色 PNG（无效深度空洞以纯黑标出，零 PIL/Matplotlib 依赖）。
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path
import shutil
import struct
from typing import Any
import zlib

import numpy as np

from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

_DEFAULT_PLOTLY_CANDIDATES: tuple[Path, ...] = (
    MOBILE_MANIPULATOR_ROOT / 'generated' / 'experiments' / 'exp06_batch3' / 'visualizations' / 'plotly.min.js',
    MOBILE_MANIPULATOR_ROOT / 'generated' / 'experiments' / 'exp07_batch4' / '20261221_155731_audit' / 'plotly.min.js',
)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', crc)


def encode_rgb_png_bytes(rgb_u8: np.ndarray) -> bytes:
    """纯 Python + zlib 编码 8-bit RGB 无损 PNG（无需 PIL / Matplotlib / OpenCV）。"""
    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f'Expected HxWx3 uint8 RGB array, got {arr.shape} {arr.dtype}')
    h, w, _ = arr.shape
    raw_rows = b''.join(b'\x00' + arr[y].tobytes() for y in range(h))
    ihdr = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=6)
    return (
        b'\x89PNG\r\n\x1a\n'
        + _png_chunk(b'IHDR', ihdr)
        + _png_chunk(b'IDAT', idat)
        + _png_chunk(b'IEND', b'')
    )


def depth_to_colormap_rgb(
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    *,
    vmin_m: float | None = None,
    vmax_m: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """将米制深度图映射为伪彩色 RGB（无效空洞固定纯黑 [0,0,0]，返回 (rgb_u8, vmin, vmax)）。"""
    depth = np.asarray(depth_m, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(depth) & (depth > 0)
    out = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if not np.any(valid):
        return out, 0.0, 0.0

    vals = depth[valid]
    lo = float(np.percentile(vals, 2)) if vmin_m is None else float(vmin_m)
    hi = float(np.percentile(vals, 98)) if vmax_m is None else float(vmax_m)
    if hi <= lo + 1e-6:
        lo = float(vals.min())
        hi = max(float(vals.max()), lo + 1e-3)

    # 5-stop perceptual blue->cyan->green->yellow->red ramp (near=warm/red, far=cool/blue)
    stops_t = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    stops_rgb = np.array(
        [
            [215, 48, 39],
            [252, 141, 89],
            [254, 224, 139],
            [145, 207, 96],
            [69, 117, 180],
        ],
        dtype=np.float32,
    )
    t = np.clip((depth[valid] - lo) / (hi - lo), 0.0, 1.0)
    r = np.interp(t, stops_t, stops_rgb[:, 0])
    g = np.interp(t, stops_t, stops_rgb[:, 1])
    b = np.interp(t, stops_t, stops_rgb[:, 2])
    out[valid] = np.stack([r, g, b], axis=-1).round().clip(0, 255).astype(np.uint8)
    return out, lo, hi


def write_colored_ply(
    path: str | Path,
    xyz_optical_m: np.ndarray,
    rgb_u8: np.ndarray,
    *,
    comments: tuple[str, ...] = (),
) -> Path:
    """写出标准二进制小端 PLY 彩色点云（相机光学系，单位米）。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(xyz_optical_m, dtype=np.float32).reshape(-1, 3)
    cols = np.asarray(rgb_u8, dtype=np.uint8).reshape(-1, 3)
    if len(pts) != len(cols):
        raise ValueError(f'Point count ({len(pts)}) != color count ({len(cols)})')
    if len(pts) > 0 and not np.isfinite(pts).all():
        raise ValueError('Refusing to write PLY with non-finite coordinates')

    header_lines = [
        'ply',
        'format binary_little_endian 1.0',
    ]
    for c in comments:
        safe_c = str(c).replace('\n', ' ').replace('\r', ' ')
        header_lines.append(f'comment {safe_c}')
    header_lines.extend([
        f'element vertex {len(pts)}',
        'property float x',
        'property float y',
        'property float z',
        'property uchar red',
        'property uchar green',
        'property uchar blue',
        'end_header\n',
    ])
    dtype = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('r', 'u1'), ('g', 'u1'), ('b', 'u1')])
    buf = np.empty(len(pts), dtype=dtype)
    if len(pts) > 0:
        buf['x'] = pts[:, 0]
        buf['y'] = pts[:, 1]
        buf['z'] = pts[:, 2]
        buf['r'] = cols[:, 0]
        buf['g'] = cols[:, 1]
        buf['b'] = cols[:, 2]
    with out_path.open('wb') as f:
        f.write('\n'.join(header_lines).encode('ascii'))
        f.write(buf.tobytes())
    return out_path


def _find_local_plotly_js() -> Path | None:
    for cand in _DEFAULT_PLOTLY_CANDIDATES:
        if cand.is_file():
            return cand
    return None


def _optical_frustum_vertices(K: np.ndarray, hw: tuple[int, int], depth_m: float = 0.25) -> list[list[float]]:
    h, w = int(hw[0]), int(hw[1])
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    corners = [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]
    pts = [[0.0, 0.0, 0.0]]
    for u, v in corners:
        pts.append([round((u - cx) * depth_m / fx, 4), round((v - cy) * depth_m / fy, 4), round(depth_m, 4)])
    return pts


def export_real_pointcloud_bundle(
    *,
    out_dir: str | Path,
    stem: str,
    xyz_optical_m: np.ndarray,
    rgb_points_u8: np.ndarray,
    rgb_image_u8: np.ndarray,
    depth_m: np.ndarray,
    valid_depth_mask: np.ndarray,
    intrinsics: np.ndarray,
    inspection_summary: dict[str, Any],
    max_html_points: int = 25000,
    title: str | None = None,
) -> dict[str, str]:
    """导出实机光学系点云可视化套件（PLY + RGB PNG + Depth PNG + 离线交互 HTML）。"""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    pts = np.asarray(xyz_optical_m, dtype=np.float32).reshape(-1, 3)
    cols = np.asarray(rgb_points_u8, dtype=np.uint8).reshape(-1, 3)
    if len(pts) != len(cols):
        raise ValueError(f'Point count ({len(pts)}) != color count ({len(cols)})')

    # 1. Full-resolution binary PLY in optical coordinates
    ply_path = write_colored_ply(
        out_root / f'{stem}_optical.ply',
        pts,
        cols,
        comments=(
            f"source_kind={inspection_summary.get('source_kind', 'real_data_replay')}",
            f"frame_id={inspection_summary.get('optical_frame', 'camera_color_optical_frame')}",
            'units=metres (optical_frame: +X right, +Y down, +Z forward)',
            f"calibration_id={inspection_summary.get('calibration_id', '')}",
            f"session_id={inspection_summary.get('session_id', '')}",
        ),
    )

    # 2. Lossless RGB & Depth preview PNGs
    rgb_png_bytes = encode_rgb_png_bytes(rgb_image_u8)
    depth_rgb, d_lo, d_hi = depth_to_colormap_rgb(depth_m, valid_depth_mask)
    depth_png_bytes = encode_rgb_png_bytes(depth_rgb)
    rgb_png_path = out_root / f'{stem}_rgb.png'
    depth_png_path = out_root / f'{stem}_depth.png'
    rgb_png_path.write_bytes(rgb_png_bytes)
    depth_png_path.write_bytes(depth_png_bytes)

    # 3. Copy local plotly.min.js if available (zero network required)
    plotly_src = _find_local_plotly_js()
    plotly_script_tag = '<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>'
    plotly_local_copy = None
    if plotly_src is not None:
        dst_js = out_root / 'plotly.min.js'
        if not dst_js.exists():
            shutil.copy2(plotly_src, dst_js)
        plotly_script_tag = '<script src="plotly.min.js"></script>'
        plotly_local_copy = str(dst_js)

    # Deterministic stride subsample for smooth browser WebGL interaction
    if len(pts) > int(max_html_points) and int(max_html_points) > 0:
        idx = np.linspace(0, len(pts) - 1, int(max_html_points), dtype=np.int64)
        vis_pts = pts[idx]
        vis_cols = cols[idx]
    else:
        vis_pts = pts
        vis_cols = cols

    frustum = _optical_frustum_vertices(intrinsics, depth_m.shape, depth_m=0.20)
    payload = {
        'x': [round(float(v), 4) for v in vis_pts[:, 0]] if len(vis_pts) else [],
        'y': [round(float(v), 4) for v in vis_pts[:, 1]] if len(vis_pts) else [],
        'z': [round(float(v), 4) for v in vis_pts[:, 2]] if len(vis_pts) else [],
        'rgb': [f'rgb({int(c[0])},{int(c[1])},{int(c[2])})' for c in vis_cols],
        'frustum': frustum,
        'n_total_points': int(len(pts)),
        'n_displayed_points': int(len(vis_pts)),
        'depth_colormap_range_m': [round(d_lo, 4), round(d_hi, 4)],
    }

    page_title = title or f'Real RGB-D Optical Point Cloud · {stem}'
    rgb_b64 = base64.b64encode(rgb_png_bytes).decode('ascii')
    depth_b64 = base64.b64encode(depth_png_bytes).decode('ascii')
    meta_json_str = html.escape(json.dumps(inspection_summary, indent=2, ensure_ascii=False))
    payload_json_str = json.dumps(payload, separators=(',', ':'))

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>{html.escape(page_title)}</title>
{plotly_script_tag}
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; background: #10141a; color: #e8eef5; }}
  .header {{ padding: 12px 18px; background: #18202a; border-bottom: 1px solid #2b3847; display: flex; justify-content: space-between; align-items: center; }}
  .badge {{ display: inline-block; padding: 3px 8px; border-radius: 4px; font-size: 12px; font-weight: 600; margin-left: 8px; background: #264653; color: #90e0ef; }}
  .warn {{ background: #5a2a27; color: #ffd6d2; }}
  .grid {{ display: grid; grid-template-columns: 1.6fr 1fr; gap: 12px; padding: 12px; height: calc(100vh - 60px); box-sizing: border-box; }}
  .panel {{ background: #161d26; border: 1px solid #2b3847; border-radius: 6px; padding: 10px; display: flex; flex-direction: column; overflow: auto; }}
  #plot {{ width: 100%; flex: 1; min-height: 460px; }}
  .imgs {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 10px; }}
  .imgs figure {{ margin: 0; background: #0d1117; padding: 6px; border-radius: 4px; }}
  .imgs img {{ width: 100%; height: auto; display: block; border-radius: 2px; }}
  .imgs figcaption {{ font-size: 12px; color: #9fb0c3; margin-top: 4px; }}
  .controls {{ margin-bottom: 8px; display: flex; gap: 10px; align-items: center; font-size: 13px; }}
  button {{ background: #243447; color: #e8eef5; border: 1px solid #3c536e; padding: 5px 10px; border-radius: 4px; cursor: pointer; }}
  button:hover {{ background: #314862; }}
  pre {{ font-size: 11px; line-height: 1.4; background: #0d1117; padding: 10px; border-radius: 4px; overflow: auto; margin: 0; color: #cde2f7; }}
</style>
</head>
<body>
<div class="header">
  <div>
    <strong>{html.escape(page_title)}</strong>
    <span class="badge">{html.escape(str(inspection_summary.get('source_kind', 'real_data_replay')))}</span>
    <span class="badge">{html.escape(str(inspection_summary.get('optical_frame', 'camera_color_optical_frame')))}</span>
    <span class="badge warn">Optical Frame Only · No Fabricated World Pose</span>
  </div>
  <div style="font-size:12px;color:#9fb0c3;">
    总有效点: {len(pts):,} · 渲染抽样: {len(vis_pts):,} · 深度色标: [{d_lo:.3f}, {d_hi:.3f}] m
  </div>
</div>
<div class="grid">
  <div class="panel">
    <div class="controls">
      <span>着色模式:</span>
      <button onclick="renderPlot('rgb')">原始 RGB</button>
      <button onclick="renderPlot('z')">光轴深度 Z (m)</button>
      <span style="color:#9fb0c3;">坐标系约定: +X 右(红), +Y 下(绿), +Z 前(蓝), 单位米</span>
    </div>
    <div id="plot"></div>
  </div>
  <div class="panel">
    <div class="imgs">
      <figure>
        <img src="data:image/png;base64,{rgb_b64}" alt="RGB" />
        <figcaption>原始 RGB ({rgb_image_u8.shape[1]}x{rgb_image_u8.shape[0]})</figcaption>
      </figure>
      <figure>
        <img src="data:image/png;base64,{depth_b64}" alt="Depth" />
        <figcaption>有效深度 Z（红近蓝远，黑为空洞）</figcaption>
      </figure>
    </div>
    <pre>{meta_json_str}</pre>
  </div>
</div>
<script>
const DATA = {payload_json_str};
function frustumTrace() {{
  const f = DATA.frustum;
  const edges = [[0,1],[0,2],[0,3],[0,4],[1,2],[2,3],[3,4],[4,1]];
  const fx=[], fy=[], fz=[];
  for (const [a,b] of edges) {{
    fx.push(f[a][0], f[b][0], null);
    fy.push(f[a][1], f[b][1], null);
    fz.push(f[a][2], f[b][2], null);
  }}
  return {{ type:'scatter3d', mode:'lines', name:'Camera Frustum (0.20m)', x:fx, y:fy, z:fz, line:{{color:'#ffd166', width:3}} }};
}}
function axisTrace(name, end, color) {{
  return {{ type:'scatter3d', mode:'lines', name:name, x:[0,end[0]], y:[0,end[1]], z:[0,end[2]], line:{{color:color, width:5}} }};
}}
function renderPlot(mode) {{
  const marker = mode === 'rgb'
    ? {{ size: 2.0, color: DATA.rgb }}
    : {{ size: 2.0, color: DATA.z, colorscale: 'Turbo', reversescale: true, colorbar: {{ title: 'Z (m)' }} }};
  const traces = [
    {{ type:'scatter3d', mode:'markers', name:'Optical Point Cloud', x:DATA.x, y:DATA.y, z:DATA.z, marker:marker }},
    frustumTrace(),
    axisTrace('+X optical (right)', [0.15, 0, 0], '#ff4d4f'),
    axisTrace('+Y optical (down)',  [0, 0.15, 0], '#52c41a'),
    axisTrace('+Z optical (fwd)',   [0, 0, 0.15], '#1890ff'),
  ];
  const layout = {{
    margin: {{l:0, r:0, t:0, b:0}},
    paper_bgcolor: '#10141a',
    plot_bgcolor: '#10141a',
    font: {{color: '#e8eef5'}},
    scene: {{
      aspectmode: 'data',
      xaxis: {{title: 'X_opt (m)', gridcolor: '#2b3847'}},
      yaxis: {{title: 'Y_opt (m)', gridcolor: '#2b3847'}},
      zaxis: {{title: 'Z_opt (m)', gridcolor: '#2b3847'}},
      camera: {{ eye: {{x: 0.4, y: -0.7, z: -1.1}}, up: {{x: 0, y: -1, z: 0}} }}
    }},
    legend: {{x: 0.01, y: 0.99, bgcolor: 'rgba(16,20,26,0.75)'}}
  }};
  Plotly.newPlot('plot', traces, layout, {{responsive: true}});
}}
renderPlot('rgb');
</script>
</body>
</html>
"""
    html_path = out_root / f'{stem}_optical_viewer.html'
    html_path.write_text(html_doc, encoding='utf-8')

    result = {
        'ply_path': str(ply_path),
        'html_path': str(html_path),
        'rgb_png_path': str(rgb_png_path),
        'depth_png_path': str(depth_png_path),
    }
    if plotly_local_copy is not None:
        result['plotly_js_path'] = plotly_local_copy
    return result


__all__ = [
    'encode_rgb_png_bytes',
    'depth_to_colormap_rgb',
    'write_colored_ply',
    'export_real_pointcloud_bundle',
]
