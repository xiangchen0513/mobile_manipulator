"""离线装饰连杆覆盖审计；只读 USD，不启动 Isaac、不修改碰撞。

将基座所有 collision mesh 合成凸包作为保守外包，再与两指凸包并集比较。
外包之外的可见网格顶点可证明漏覆盖；外包以内不等于 PhysX 实际覆盖。
"""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.spatial import ConvexHull
from pxr import Usd, UsdGeom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mobile_manipulator.scene.gripper_visuals import outer_link_transform


def run():
    stage = Usd.Stage.Open(str(ROOT/'description/parallel_gripper.usda'))
    cache = UsdGeom.XformCache()
    root = '/car_with_xarm'
    base = stage.GetPrimAtPath(root+'/xarm_link6')
    inverse = cache.GetLocalToWorldTransform(base).GetInverse()

    def points(prim):
        matrix = np.array(cache.GetLocalToWorldTransform(prim)*inverse)
        vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        return vertices @ matrix[:3, :3] + matrix[3, :3]

    meshes = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root+'/xarm_link6/collisions'),
              Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
    base_points = np.concatenate([points(p) for p in meshes])
    base_hull = ConvexHull(base_points)
    result = dict(method='normalized convex halfspaces, not AABB overlap',
                  base_collision_meshes=[str(p.GetPath()) for p in meshes], states={},
                  limitation='Base hull is an outer bound; inside is not proof of cooked PhysX coverage. '
                             'Vertex fractions are not surface-area fractions. Contact offsets not included.')
    plots = []
    finger_relative = {side: [] for side in ('left', 'right')}
    for label, q in [('open', .043), ('mid', .0215), ('closed', 0.)]:
        fingers = [points(stage.GetPrimAtPath(root+'/xarm_'+side+'_finger/parallel_shape'))
                   + np.array([0, sign*(q-.043), 0])
                   for side, sign in [('left', 1), ('right', -1)]]
        hulls = [base_hull, *(ConvexHull(v) for v in fingers)]
        rows, decorations = {}, []
        for side, sign in [('left', 1), ('right', -1)]:
            prim = stage.GetPrimAtPath(root+'/xarm_link6/parallel_visuals/'+side+'_outer')
            attr = lambda name: np.array(prim.GetAttribute('visual:'+name).Get())
            matrix = np.array(outer_link_transform(attr('baseAnchor'), attr('sourceTip'),
                              attr('closedTip')+q*attr('motionAxis')))
            vertices = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(str(prim.GetPath())+'/mesh')).GetPointsAttr().Get())
            vertices = np.unique(vertices @ matrix[:3, :3]+matrix[3, :3], axis=0)
            # 每个凸包最大半空间违反量 <= 真实点到该凸包距离；并集取最小值。
            distances = np.stack([(vertices @ h.equations[:, :3].T+h.equations[:, 3]).max(1)
                                  for h in hulls], axis=1).min(1)
            worst = int(distances.argmax())
            rows[side] = dict(bounds_m=[vertices.min(0).tolist(), vertices.max(0).tolist()],
                sampled_vertices=len(vertices), outside_vertices=int((distances > 1e-4).sum()),
                separation_lower_bound_mm=float(distances[worst]*1000),
                witness_base_frame_m=vertices[worst].tolist())
            finger_center = np.array([0, sign*((.002+.03192934)/2+q), .1285])
            finger_relative[side].append(vertices-finger_center)
            decorations.append((vertices, distances > 1e-4))
        result['states'][label] = rows
        plots.append((label, fingers, decorations))
    result['three_state_finger_attached_full_box_m'] = {
        side: [np.concatenate(v).min(0).tolist(), np.concatenate(v).max(0).tolist()]
        for side, v in finger_relative.items()}
    out = ROOT/'generated/evidence/gripper_visual_coverage'
    out.mkdir(parents=True, exist_ok=True)
    (out/'report.json').write_text(json.dumps(result, indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    for ax, (label, fingers, decorations) in zip(axes, plots):
        for vertices, color, name in [(base_points, 'gray', 'base outer hull'),
                                      (fingers[0], 'blue', 'finger hull'), (fingers[1], 'blue', None)]:
            projected = vertices[:, [1, 2]]*1000
            ids = ConvexHull(projected).vertices
            ax.fill(projected[ids, 0], projected[ids, 1], color=color, alpha=.18, label=name)
        for vertices, outside in decorations:
            ax.scatter(vertices[:, 1]*1000, vertices[:, 2]*1000, s=3, color='green')
            ax.scatter(vertices[outside, 1]*1000, vertices[outside, 2]*1000, s=7, color='red')
        ax.set(title=label, xlabel='base Y (mm)', ylabel='base Z (mm)', aspect='equal')
        ax.invert_yaxis()
    axes[0].legend(fontsize=7)
    fig.suptitle('YZ projection only; red = outside conservative collision hull union')
    fig.tight_layout()
    fig.savefig(out/'coverage_yz.png', dpi=150)
    print(json.dumps(result['states'], indent=2))


if __name__ == '__main__':
    run()
