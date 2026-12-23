"""RGB 输入、optical Z 米制深度；纯 NumPy/SciPy，无仿真真值依赖。"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import label


@dataclass(frozen=True)
class PerceptionConfig:
    red_hue: tuple = (0.045, 0.96)  # h <= first OR h >= second, normalized [0,1]
    blue_hue: tuple = (0.53, 0.72)
    min_saturation: float = .45
    min_value: float = .12
    min_component_pixels: int = 12
    min_depth_pixels: int = 12
    max_depth_m: float = 3.
    voxel_m: float = .005
    # Optional task prior in the caller's reference frame, not hidden object pose.
    reference_roi: tuple | None = None


def components(mask, minimum):
    labels, _ = label(mask)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= minimum
    keep[0] = False
    return keep[labels]


def backproject(depth_m, K, mask):
    """Pixel centres (integer u,v); returns Nx3 optical coordinates in metres."""
    depth = np.asarray(depth_m)
    K = np.asarray(K)
    if depth.ndim != 2 or mask.shape != depth.shape or K.shape != (3, 3):
        raise ValueError('depth/mask/K shape mismatch')
    if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError('invalid pinhole intrinsics')
    v, u = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    z = depth[v, u]
    return np.column_stack(((u-K[0, 2])*z/K[0, 0], (v-K[1, 2])*z/K[1, 1], z))


def transform_points(points, T_reference_optical):
    """p_reference = T_reference_optical @ p_optical (homogeneous columns)."""
    T = np.asarray(T_reference_optical)
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
        raise ValueError('invalid rigid transform')
    if not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5) or np.linalg.det(T[:3, :3]) < 0:
        raise ValueError('rotation must be right-handed and orthonormal')
    return np.asarray(points) @ T[:3, :3].T + T[:3, 3]


def describe_points(points):
    """Visible surface statistics, deliberately NOT a completed object centre."""
    if not len(points):
        return dict(valid=False, count=0, visible_centroid_m=None, aabb_m=None, extent_m=None)
    lo, hi = points.min(0), points.max(0)
    return dict(valid=True, count=len(points), visible_centroid_m=points.mean(0).tolist(),
                aabb_m=[lo.tolist(), hi.tolist()], extent_m=(hi-lo).tolist(),
                std_m=points.std(0).tolist())


def perceive(rgb, depth_m, K, T_reference_optical, cfg=PerceptionConfig()):
    from matplotlib.colors import rgb_to_hsv
    if rgb.dtype != np.uint8 or rgb.shape != (*depth_m.shape, 3):
        raise ValueError('expected aligned RGB uint8 HxWx3 and optical Z HxW')
    hsv = rgb_to_hsv(rgb.astype(float)/255.)
    h, s, v = np.moveaxis(hsv, -1, 0)
    good_color = (s >= cfg.min_saturation) & (v >= cfg.min_value)
    valid = np.isfinite(depth_m) & (depth_m > 0) & (depth_m < cfg.max_depth_m)
    masks = dict(target=((h <= cfg.red_hue[0]) | (h >= cfg.red_hue[1])) & good_color,
                 obstacle=(h >= cfg.blue_hue[0]) & (h <= cfg.blue_hue[1]) & good_color)
    result = {}
    for name, mask in masks.items():
        mask = components(mask, cfg.min_component_pixels)
        points = transform_points(backproject(depth_m, K, mask & valid), T_reference_optical)
        if cfg.reference_roi is not None:
            lo, hi = np.asarray(cfg.reference_roi)
            inside = ((points >= lo) & (points <= hi)).all(1)
            # Reject known out-of-workspace depth pixels; retain missing depths in color mask.
            vv, uu = np.nonzero(mask & valid)
            mask[vv[~inside], uu[~inside]] = False
            mask = components(mask, cfg.min_component_pixels)
            points = transform_points(backproject(depth_m, K, mask & valid), T_reference_optical)
        count, valid_count = int(mask.sum()), int((mask & valid).sum())
        result[name+'_mask'] = mask
        result[name+'_points'] = points
        result[name] = dict(visible_pixels=count, valid_depth_pixels=valid_count,
            valid_depth_ratio=valid_count/count if count else 0.,
            valid=valid_count >= cfg.min_depth_pixels, **{'geometry': describe_points(points)})
    return result


class VoxelAccumulator:
    """Simple observed-point deduplication, not an occupancy/TSDF map."""
    def __init__(self, voxel_m=.005):
        if not np.isfinite(voxel_m) or voxel_m <= 0:
            raise ValueError('positive voxel size required')
        self.voxel_m = voxel_m
        self.reset(None)

    def reset(self, generation):
        self.generation = generation
        self.visited = []
        self.cells = {}

    def add(self, points, *, view_id, generation):
        if self.generation is not None and generation < self.generation:
            raise ValueError('stale reset generation')
        if generation != self.generation:
            self.reset(generation)
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if not np.isfinite(points).all():
            raise ValueError('nonfinite accumulated points')
        before = len(self.cells)
        keys, inverse = np.unique(np.floor(points/self.voxel_m).astype(np.int64), axis=0, return_inverse=True)
        sums = np.zeros((len(keys), 3)); np.add.at(sums, inverse, points)
        counts = np.bincount(inverse, minlength=len(keys))
        for key, total, count in zip(keys, sums, counts):
            key = tuple(key)
            old_total, old_count = self.cells.get(key, (np.zeros(3), 0))
            self.cells[key] = (old_total+total, old_count+int(count))
        self.visited.append(view_id)
        return dict(raw_points=len(points), new_voxels=len(self.cells)-before,
                    cumulative_voxels=len(self.cells), visited=list(self.visited), generation=generation)

    @property
    def points(self):
        return np.asarray([s/n for s, n in self.cells.values()], dtype=float).reshape(-1, 3)
