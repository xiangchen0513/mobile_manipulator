"""平行夹爪的被动装饰连杆；只读取 joint_pos，只写视觉 Xform。"""
import numpy as np
from pxr import Gf, UsdGeom


def outer_link_transform(anchor, source_tip, target_tip):
    """将旧连杆的两个装饰铰点对齐；仅沿杆长缩放，非物理运动学。"""
    source = np.asarray(source_tip, dtype=float)
    target = np.asarray(target_tip, dtype=float) - np.asarray(anchor, dtype=float)
    length = np.linalg.norm(source)
    unit = source / length
    stretch = np.eye(3) + (np.linalg.norm(target)/length-1)*np.outer(unit, unit)
    scale = Gf.Matrix4d(1.)
    for i in range(3):
        for j in range(3):
            scale[i, j] = float(stretch[i, j])
    rotation = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(*source), Gf.Vec3d(*target)))
    return scale * rotation * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*anchor))


class ParallelGripperVisuals:
    def __init__(self, stage, robot, root='/World/Robot'):
        self.robot = robot
        self.links = []
        path = root + '/xarm_link6/parallel_visuals'
        group = stage.GetPrimAtPath(path)
        if not group.IsValid():  # 旧模型不增加视觉节点或动画。
            return
        for side in ('left', 'right'):
            prim = stage.GetPrimAtPath(path + '/' + side + '_outer')
            name = prim.GetAttribute('visual:jointName').Get()
            ids, names = robot.find_joints([name], preserve_order=True)
            if names != [name]:
                raise ValueError('Decorative link joint missing: '+name)
            self.links.append((ids[0], UsdGeom.Xformable(prim).GetOrderedXformOps()[0],
                prim.GetAttribute('visual:baseAnchor').Get(),
                prim.GetAttribute('visual:sourceTip').Get(),
                np.array(prim.GetAttribute('visual:closedTip').Get()),
                np.array(prim.GetAttribute('visual:motionAxis').Get())))

    def update(self):
        if not self.links:
            return
        positions = self.robot.data.joint_pos[0, [row[0] for row in self.links]].detach().cpu().tolist()
        for q, (_, op, anchor, source, closed_tip, axis) in zip(positions, self.links):
            op.Set(outer_link_transform(anchor, source, closed_tip + axis*q))
