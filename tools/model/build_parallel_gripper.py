"""生成独立、可版本管理的 USD override；不重导入或保存旧资产。

需要 pxr（可直接使用安装的 USD Python 库）；无需启动 SimulationApp。
"""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from mobile_manipulator.config.gripper_control_cfg import GRIPPER_CONTROL_CFG as LEGACY
from mobile_manipulator.config.gripper_parallel_control_cfg import PARALLEL_GRIPPER_CFG as CFG
from mobile_manipulator.scene.gripper_visuals import outer_link_transform


def build(output=ROOT / 'description/parallel_gripper.usda'):
    # 在匿名层构建，仅 Export 新层；旧 USD 始终只读。
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().subLayerPaths = [str(ROOT / 'assets/mobile_manipulator_v02_collisionfix.usd')]
    root = '/car_with_xarm'
    stage.SetDefaultPrim(stage.GetPrimAtPath(root))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    base = stage.GetPrimAtPath(root + '/xarm_link6')
    mount = UsdGeom.XformCache().GetLocalToWorldTransform(base)
    for name in (LEGACY.driver_joint_name, *LEGACY.follower_joint_names):
        stage.OverridePrim(root + '/joints/' + name).SetActive(False)
    for side in ('left', 'right'):
        for part in ('inner_knuckle', 'outer_knuckle'):
            stage.OverridePrim(f'{root}/xarm_{side}_{part}').SetActive(False)
    sx, sy, sz = CFG.finger_size
    inertia = Gf.Vec3f(*(CFG.finger_mass * v / 12 for v in
                        (sy*sy+sz*sz, sx*sx+sz*sz, sx*sx+sy*sy)))
    for side, sign, name in (('left', 1, CFG.driver_joint_name),
                             ('right', -1, CFG.follower_joint_names[0])):
        path = f'{root}/xarm_{side}_finger'
        body = stage.GetPrimAtPath(path)
        visuals = stage.GetPrimAtPath(path + '/visuals')
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path + f'/visuals/{side}_finger/mesh'))
        cache = UsdGeom.XformCache()
        inv_body = cache.GetLocalToWorldTransform(body).GetInverse()
        mesh_to_body = cache.GetLocalToWorldTransform(mesh.GetPrim()) * inv_body
        vertices = np.array(mesh.GetPointsAttr().Get())
        matrix = np.array(mesh_to_body)
        vertices = vertices @ matrix[:3, :3] + matrix[3, :3]
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        if not np.allclose(hi-lo, CFG.finger_size, atol=1e-7, rtol=0):
            raise ValueError('G1 visual bounds changed; recheck parallel collision/face alignment')
        center_shift = Gf.Matrix4d().SetTranslate(Gf.Vec3d(*(-(lo+hi)/2)))
        visual_transform = UsdGeom.Xformable(visuals).GetLocalTransformation() * center_shift
        for child in list(body.GetChildren()):
            if child != visuals:
                stage.OverridePrim(child.GetPath()).SetActive(False)
        # 只复用视觉引用/材质，按包络中心平移，不缩放、旋转或复制源网格。
        UsdGeom.Xformable(visuals).MakeMatrixXform().Set(visual_transform)
        closed_y = sign * (CFG.minimum_gap + sy) / 2
        local = Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, closed_y + sign*CFG.q_max, CFG.finger_center_z))
        UsdGeom.Xformable(body).MakeMatrixXform().Set(local * mount)
        mass = UsdPhysics.MassAPI.Apply(body)
        mass.CreateMassAttr(CFG.finger_mass)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0))
        mass.CreateDiagonalInertiaAttr(inertia)
        mass.CreatePrincipalAxesAttr(Gf.Quatf(1))
        shape = UsdGeom.Mesh.Define(stage, path + '/parallel_shape')
        mesh_source = ROOT / 'assets/configuration/mobile_manipulator_v02_merged_base.usd'
        shape.GetPrim().GetReferences().AddReference(str(mesh_source), f'/meshes/{side}_finger/mesh')
        # Collider 只引用几何；阻断跨引用范围的旧渲染材质路径，视觉保留原材质。
        shape.GetPrim().GetRelationship('material:binding').SetTargets([])
        shape.MakeMatrixXform().Set(mesh_to_body * center_shift)
        shape.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr('convexHull')
        # 只恢复两根 outer_knuckle 的视觉；不引用旧 link / joint / collision。
        outer_joint = 'xarm_drive_joint' if side == 'left' else 'xarm_right_outer_knuckle_joint'
        anchor = UsdPhysics.Joint(stage.GetPrimAtPath(root+'/joints/'+outer_joint)).GetLocalPos0Attr().Get()
        source_tip = UsdPhysics.Joint(stage.GetPrimAtPath(root+f'/joints/xarm_{side}_finger_joint')).GetLocalPos0Attr().Get()
        closed_tip = Gf.Vec3d(0, closed_y, CFG.finger_center_z) + visual_transform.ExtractTranslation()
        decoration = UsdGeom.Xform.Define(stage, root+f'/xarm_link6/parallel_visuals/{side}_outer')
        dp = decoration.GetPrim()
        for key, value in [('baseAnchor',anchor), ('sourceTip',source_tip),
                           ('closedTip',closed_tip), ('motionAxis',(0,sign,0))]:
            dp.CreateAttribute('visual:'+key, Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*value))
        dp.CreateAttribute('visual:jointName', Sdf.ValueTypeNames.String).Set(name)
        decoration.AddTransformOp().Set(outer_link_transform(anchor, source_tip,
            np.array(closed_tip) + np.array([0, sign*CFG.q_max, 0])))
        decorative_mesh = UsdGeom.Mesh.Define(stage, str(dp.GetPath())+'/mesh')
        decorative_mesh.GetPrim().GetReferences().AddReference(str(mesh_source), f'/meshes/{side}_outer_knuckle/mesh')
        decorative_mesh.GetPrim().GetRelationship('material:binding').SetTargets([root+'/Looks/DefaultMaterial'])
        joint = UsdPhysics.PrismaticJoint.Define(stage, root + '/joints/' + name)
        joint.CreateBody0Rel().SetTargets([base.GetPath()])
        joint.CreateBody1Rel().SetTargets([body.GetPath()])
        joint.CreateAxisAttr('Y')
        joint.CreateLocalPos0Attr(Gf.Vec3f(0, closed_y, CFG.finger_center_z))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        # 右侧正 q 沿基座 -Y；两个 joint frame 同转，不引入手指转动。
        rot = Gf.Quatf(1) if sign == 1 else Gf.Quatf(0, 0, 0, 1)
        joint.CreateLocalRot0Attr(rot)
        joint.CreateLocalRot1Attr(rot)
        joint.CreateLowerLimitAttr(CFG.q_min)
        joint.CreateUpperLimitAttr(CFG.q_max)
        prim = joint.GetPrim()
        prim.AddAppliedSchema('PhysxJointAPI')
        prim.CreateAttribute('physxJoint:maxJointVelocity', Sdf.ValueTypeNames.Float).Set(CFG.max_velocity)
        if side == 'left':
            drive = UsdPhysics.DriveAPI.Apply(prim, 'linear')
            drive.CreateTypeAttr('force')
            drive.CreateStiffnessAttr(CFG.stiffness)
            drive.CreateDampingAttr(CFG.damping)
            drive.CreateMaxForceAttr(CFG.max_force)
            drive.CreateTargetPositionAttr(CFG.q_max)
            drive.CreateTargetVelocityAttr(0.)
        else:
            # 4.5 官方 prismatic mimic 测试支持单 DOF rotX 实例名。
            # 零 compliance 是机械同步约束，不是无限刚度/无限力 Drive。
            prim.AddAppliedSchema('PhysxMimicJointAPI:rotX')
            prim.CreateRelationship('physxMimicJoint:rotX:referenceJoint').SetTargets(
                [root + '/joints/' + CFG.driver_joint_name])
            for key, value in dict(gearing=-1., offset=0., naturalFrequency=0., dampingRatio=0.).items():
                prim.CreateAttribute('physxMimicJoint:rotX:'+key, Sdf.ValueTypeNames.Float).Set(value)
    layer = stage.GetRootLayer()
    # 相对路径只写入落盘文本，避免匿名 stage 重新解析无锚点的相对路径。
    output.write_text(layer.ExportToString().replace(str(ROOT / 'assets')+'/', '../assets/'))
    return output


if __name__ == '__main__':
    print(build())
