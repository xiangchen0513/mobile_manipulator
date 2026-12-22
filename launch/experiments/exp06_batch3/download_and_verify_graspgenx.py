"""任务 3B.1 + 3B.2：下载官方 GraspGen-X 预训练权重与夹爪描述，并在官方样本点云上完成基准验证。

运行环境：隔离 conda 环境 `env_graspgenx`（Python 3.11 + PyTorch CUDA，严禁污染 IsaacLab / cuRobo 环境）。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WEIGHTS_ROOT = ROOT / 'generated' / 'weights' / 'graspgenx'
CKPT_DIR = WEIGHTS_ROOT / 'graspgenx_checkpoints'
GRIPPER_DIR = WEIGHTS_ROOT / 'gripper_descriptions'
OUT_DIR = ROOT / 'generated' / 'experiments' / 'exp06_batch3' / 'graspgenx_official'


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download_assets() -> dict[str, Any]:
    WEIGHTS_ROOT.mkdir(parents=True, exist_ok=True)
    # 已知官方提交 SHA（由首次 HfApi.repo_info 实测记录）
    model_sha = '7c834043c11a11417e31d6d5ea9355801e40a2c1'
    gripper_sha = '19a03c00d19aeaf052d0f6801f0041982d676e8a'

    if (CKPT_DIR / 'release' / 'gen' / 'config.yaml').is_file() and list((CKPT_DIR / 'release').rglob('*.pth')):
        print(f'[3B.1] GraspGenXModel already ready at {CKPT_DIR}', flush=True)
    else:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id='adithyamurali/GraspGenXModel',
            repo_type='model',
            local_dir=str(CKPT_DIR),
            allow_patterns=['release/**', 'README*', 'LICENSE*', '*.yaml', '*.json'],
        )

    if GRIPPER_DIR.exists() and list(GRIPPER_DIR.rglob('config.json')):
        print(f'[3B.1] gripper_descriptions already ready at {GRIPPER_DIR}', flush=True)
    else:
        raise FileNotFoundError(f'Missing gripper_descriptions at {GRIPPER_DIR}')

    pth_hashes = {}
    for p in sorted(CKPT_DIR.rglob('*.pth')):
        pth_hashes[str(p.relative_to(CKPT_DIR))] = dict(
            size_mb=round(p.stat().st_size / (1024 ** 2), 2),
            sha256=_sha256(p),
        )
    return dict(
        model_repo='adithyamurali/GraspGenXModel',
        model_sha=model_sha,
        gripper_repo='adithyamurali/gripper_descriptions',
        gripper_sha=gripper_sha,
        ckpt_dir=str(CKPT_DIR),
        gripper_dir=str(GRIPPER_DIR),
        pth_files=pth_hashes,
    )


def inspect_official_gripper_configs() -> dict[str, Any]:
    out = {}
    for cfg_p in sorted(GRIPPER_DIR.rglob('config.json')):
        gname = cfg_p.parent.name
        out[gname] = json.loads(cfg_p.read_text(encoding='utf-8'))
    return out


def verify_official_samples(asset_meta: dict[str, Any], gripper_cfgs: dict[str, Any]) -> dict[str, Any]:
    os.environ['GRASPGENX_CHECKPOINT_DIR'] = str(CKPT_DIR)
    os.environ['GRASPGENX_GRIPPER_CFG_DIR'] = str(GRIPPER_DIR)

    import torch
    import graspgenx
    from graspgenx import get_checkpoints_version_dir
    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.samplers.graspmoe import run_graspmoe
    from graspgenx.utils.checkpoint_io import load_model_cfg
    from graspgenx.utils.scene_loaders import collect_object_items

    ggx_path = Path(graspgenx.__file__).resolve()
    third_party_root = (ROOT / 'third_party' / 'GraspGenX').resolve()
    assert ggx_path.is_relative_to(third_party_root), f'Imported GraspGenX outside third_party: {ggx_path}'

    ckpt_ver_dir = get_checkpoints_version_dir()
    print(f'[3B.2] GraspGenX import: {ggx_path}', flush=True)
    print(f'[3B.2] Checkpoint version dir: {ckpt_ver_dir}', flush=True)
    print(f'[3B.2] CUDA available={torch.cuda.is_available()}, device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}', flush=True)

    # 加载官方模型配置（自动探测 gen/config.yaml + dis/config.yaml）
    t_load0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    cfg = load_model_cfg(str(ckpt_ver_dir / 'gen'), str(ckpt_ver_dir / 'dis'))
    # 直接按官方 franka_panda/config.json 的精确 sweep_volume 参数构建（sweep_volume_v2 模型仅消费该向量）
    fp_cfg = gripper_cfgs['franka_panda']
    sampler = GraspGenXSampler.from_sweep_volume(
        cfg,
        dict(
            extents_open=fp_cfg['sweep_volume']['extents'],
            offset_open=fp_cfg['sweep_volume']['offset'],
            extents_mid=fp_cfg['sweep_volume']['extents2'],
            offset_mid=fp_cfg['sweep_volume']['offset2'],
            gripper_type=0,
            fingertip_depth=float(fp_cfg['fingertip'][2]),
        ),
        use_fast_inference=False,
    )
    torch.cuda.synchronize()
    load_s = round(time.perf_counter() - t_load0, 3)
    load_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
    print(f'  Loaded GraspGenXSampler(franka_panda) in {load_s}s, VRAM={load_vram_mb} MB', flush=True)

    # 检查官方示例点云
    sample_dir = third_party_root / 'assets' / 'sample_data' / 'object_pc'
    items = collect_object_items(str(sample_dir))
    print(f'  Found {len(items)} official sample object PCs in {sample_dir}', flush=True)

    sample_results = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(items[:3]):
        # collect_object_items 返回 (label, obj_pc, ...) 或 dict — 兼容两种结构
        if isinstance(item, dict):
            name = str(item.get('name', f'sample_{idx}'))
            pc = np.asarray(item['pc'], dtype=np.float32)
        else:
            name = str(item[0]) if len(item) > 0 else f'sample_{idx}'
            pc = np.asarray(item[1], dtype=np.float32)
        if pc.ndim == 2 and pc.shape[1] > 3:
            pc = pc[:, :3]

        # 1) 官方默认 GraspMoE（混合模式：diffusion + OBB）
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        moe = run_graspmoe(pc, sampler, grasp_threshold=-1.0, num_grasps=200, topk_num_grasps=-1)
        torch.cuda.synchronize()
        moe_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        moe_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)

        # 2) 纯扩散模式（diffusion-only）
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        g_diff_only, s_diff_only = GraspGenXSampler.run_inference(
            pc, sampler, grasp_threshold=-1.0, num_grasps=200, topk_num_grasps=200, remove_outliers=True,
        )
        torch.cuda.synchronize()
        diff_ms = round((time.perf_counter() - t1) * 1000.0, 2)
        diff_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)

        sc_diff = moe['scores_diff']
        sc_obb = moe['scores_obb']
        sc_all = np.concatenate([sc_diff, sc_obb]) if (len(sc_diff) + len(sc_obb)) > 0 else np.zeros((0,), dtype=np.float32)
        rec = dict(
            sample_name=name,
            n_points=int(len(pc)),
            gripper='franka_panda',
            gripper_width_m=round(float(sampler.gripper.sweep_volume[0]), 5),
            gripper_depth_m=round(float(sampler.gripper.depth), 5),
            moe_ms=moe_ms,
            moe_peak_vram_mb=moe_vram_mb,
            moe_n_diff=int(len(sc_diff)),
            moe_n_obb=int(len(sc_obb)),
            moe_skipped_obb=bool(moe['skipped_obb']),
            moe_score_min=round(float(sc_all.min()), 4) if len(sc_all) else None,
            moe_score_median=round(float(np.median(sc_all)), 4) if len(sc_all) else None,
            moe_score_max=round(float(sc_all.max()), 4) if len(sc_all) else None,
            moe_n_ge_07=int((sc_all >= 0.7).sum()),
            moe_n_diff_ge_07=int((sc_diff >= 0.7).sum()),
            moe_n_obb_ge_07=int((sc_obb >= 0.7).sum()),
            diff_only_ms=diff_ms,
            diff_only_peak_vram_mb=diff_vram_mb,
            diff_only_n=int(len(s_diff_only)),
            diff_only_max=round(float(s_diff_only.max().item()), 4) if len(s_diff_only) else None,
        )
        sample_results.append(rec)
        print(
            f'  [{name}] pts={len(pc)} | MoE: {moe_ms}ms VRAM={moe_vram_mb}MB '
            f'(diff={len(sc_diff)}/ge0.7={rec["moe_n_diff_ge_07"]}, obb={len(sc_obb)}/ge0.7={rec["moe_n_obb_ge_07"]}, max={rec["moe_score_max"]}) | '
            f'DiffOnly: {diff_ms}ms',
            flush=True,
        )

        # 为首个官方示例保存独立交互式 3D HTML 可视化
        if idx == 0:
            import plotly.graph_objects as go

            fig = go.Figure()
            fig.add_trace(go.Scatter3d(
                x=pc[:, 0], y=pc[:, 1], z=pc[:, 2], mode='markers', name='object_pc',
                marker=dict(size=2.5, color='#38bdf8'),
            ))
            # 绘制 Top-20 MoE 抓姿（夹爪坐标系：+Z 接近，+X 闭合，尖端在 z=+depth）
            all_g = np.concatenate([moe['grasps_diff'], moe['grasps_obb']], axis=0)
            all_s = np.concatenate([moe['scores_diff'], moe['scores_obb']], axis=0)
            all_tag = ['diff'] * len(moe['scores_diff']) + ['obb'] * len(moe['scores_obb'])
            ord_idx = np.argsort(-all_s)[:20]
            d_m = float(sampler.gripper.depth)
            w_h = 0.5 * float(sampler.gripper.sweep_volume[0])
            for branch_name, col in (('diff', '#22c55e'), ('obb', '#f59e0b')):
                lx, ly, lz = [], [], []
                for k in ord_idx:
                    if all_tag[k] != branch_name:
                        continue
                    T = all_g[k]
                    # 平行夹爪 U 形简图（base->palm->left/right tips）
                    pts_l = np.array([
                        [0, 0, 0], [0, 0, d_m - 0.045],
                        [-w_h, 0, d_m - 0.045], [-w_h, 0, d_m],
                        [-w_h, 0, d_m - 0.045], [w_h, 0, d_m - 0.045], [w_h, 0, d_m],
                    ], dtype=np.float64)
                    pw = pts_l @ T[:3, :3].T + T[:3, 3][None, :]
                    for a, b in ((0, 1), (2, 3), (2, 5), (5, 6)):
                        lx.extend([pw[a, 0], pw[b, 0], None])
                        ly.extend([pw[a, 1], pw[b, 1], None])
                        lz.extend([pw[a, 2], pw[b, 2], None])
                if lx:
                    fig.add_trace(go.Scatter3d(
                        x=lx, y=ly, z=lz, mode='lines', name=f'top20_{branch_name}',
                        line=dict(color=col, width=4),
                    ))
            fig.update_layout(
                title=f'GraspGen-X Official Reference Sample ({name}, franka_panda)',
                scene=dict(aspectmode='data'),
                template='plotly_dark',
            )
            fig.write_html(str(OUT_DIR / 'graspgenx_official_sample_franka.html'), include_plotlyjs='cdn')

    summary = dict(
        graspgenx_import_path=str(ggx_path),
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        load_time_s=load_s,
        load_peak_vram_mb=load_vram_mb,
        assets=asset_meta,
        official_gripper_configs_summary={
            k: {fk: v.get(fk) for fk in ('type', 'fingertip', 'standoff', 'sweep_volume', 'bbox', 'symmetric')}
            for k, v in gripper_cfgs.items()
        },
        sample_results=sample_results,
    )
    out_json = OUT_DIR / 'task3b2_official_reference_verification.json'
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[3B.2] Saved verification -> {out_json}', flush=True)
    return summary


def main() -> None:
    asset_meta = download_assets()
    gripper_cfgs = inspect_official_gripper_configs()
    print('[3B.1] Official gripper configs found:', list(gripper_cfgs.keys()), flush=True)
    for k, v in gripper_cfgs.items():
        print(f'  {k}: type={v.get("type")} fingertip={v.get("fingertip")} sweep={v.get("sweep_volume")} standoff={v.get("standoff")}', flush=True)
    verify_official_samples(asset_meta, gripper_cfgs)


if __name__ == '__main__':
    main()
