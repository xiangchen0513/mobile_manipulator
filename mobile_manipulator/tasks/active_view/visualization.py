"""实际传感器结果导出；PNG 可直接查看，PLY 为 reference-frame 米制点。"""
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def ply(path, points, color):
    with path.open('w') as stream:
        stream.write(f'ply\nformat ascii 1.0\nelement vertex {len(points)}\n'
                     'property float x\nproperty float y\nproperty float z\n'
                     'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for x, y, z in points:
            stream.write(f'{x:.6f} {y:.6f} {z:.6f} {color[0]} {color[1]} {color[2]}\n')


def overlay(rgb, measured):
    image = rgb.copy()
    for role, color in [('target', [255, 0, 255]), ('obstacle', [0, 255, 255])]:
        mask = measured[role+'_mask']
        image[mask] = (.45*image[mask]+.55*np.asarray(color)).astype(np.uint8)
    return image


def cloud(ax, target, obstacle=None, cumulative=None):
    for points, color, name in [(obstacle, 'royalblue', 'obstacle'),
                                 (cumulative, 'orange', 'cumulative target'), (target, 'red', 'current target')]:
        if points is not None and len(points):
            ax.scatter(*points[::max(1, len(points)//2500)].T, s=2, c=color, label=name)
    ax.set(xlabel='world X (m)', ylabel='Y (m)', zlabel='Z (m)')
    ax.view_init(elev=28, azim=-125)
    if ax.collections:
        ax.legend(fontsize=6)


def save_view(out, name, frame, measured, cumulative, metadata):
    Image.fromarray(frame.rgb).save(out/f'{name}_rgb.png')
    Image.fromarray(overlay(frame.rgb, measured)).save(out/f'{name}_segmentation.png')
    for role in ('target', 'obstacle'):
        Image.fromarray(measured[role+'_mask'].astype(np.uint8)*255).save(out/f'{name}_{role}_mask.png')
        ply(out/f'{name}_{role}.ply', measured[role+'_points'], (230, 30, 30) if role == 'target' else (30, 80, 230))
    np.save(out/f'{name}_depth_m.npy', frame.depth_m)
    valid = frame.valid_depth
    preview = plt.get_cmap('viridis')(np.clip(np.where(valid, frame.depth_m, 0)/2., 0, 1))[:, :, :3]
    preview[~valid] = 0
    Image.fromarray((255*preview).astype(np.uint8)).save(out/f'{name}_depth_preview.png')
    ply(out/f'{name}_cumulative_target.ply', cumulative, (255, 160, 0))
    (out/f'{name}.json').write_text(json.dumps(metadata, indent=2)+'\n')
    fig = plt.figure(figsize=(8, 6))
    cloud(fig.add_subplot(111, projection='3d'), measured['target_points'], measured['obstacle_points'], cumulative)
    fig.suptitle(name+' observed points (world metres)')
    fig.savefig(out/f'{name}_cloud.png', dpi=140); plt.close(fig)


def save_summary(out, saved):
    fig = plt.figure(figsize=(14, 4*len(saved)))
    for i, (name, rgb, measured, cumulative, row) in enumerate(saved):
        ax = fig.add_subplot(len(saved), 3, 3*i+1)
        ax.imshow(rgb); ax.set_title(name+' RGB'); ax.axis('off')
        ax = fig.add_subplot(len(saved), 3, 3*i+2)
        ax.imshow(overlay(rgb, measured)); ax.axis('off')
        single = row['evaluation']['visible_centroid_error_m']
        error = 'invalid' if single is None else f'{1000*single:.1f} mm'
        ax.set_title(f"{row['target']['visible_pixels']} target pixels; centroid bias {error}")
        ax = fig.add_subplot(len(saved), 3, 3*i+3, projection='3d')
        cloud(ax, measured['target_points'], measured['obstacle_points'], cumulative)
        ax.set_title(f"{len(cumulative)} cumulative voxels (+{row['accumulation']['new_voxels']})")
    fig.tight_layout(); fig.savefig(out/'summary.png', dpi=140); plt.close(fig)
