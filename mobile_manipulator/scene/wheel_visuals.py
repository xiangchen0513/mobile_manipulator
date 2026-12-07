"""B1：固定支撑轮的纯视觉自转；不写物理状态、碰撞或控制目标。"""
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Usd, UsdGeom, UsdPhysics

WHEEL_NAMES = ('front_left_link', 'front_right_link', 'back_left_link', 'back_right_link')
# 现有网格底部滚子方向 ax/ay 分别为 +、-、-、+，名义夹角 45°。
# 无侧滑投影 n·(v - r*omega*X)=0，因此 vy 系数为 -ax/ay。
ROLLER_COEFFICIENTS = np.array([-1., 1., 1., -1.])


def center_planar_velocity(root_state, com_position, center_local):
    """Isaac root_state: link 位姿 + COM 速度；转到轮矩形中心、yaw 机体系。"""
    state = np.asarray(root_state, dtype=float)
    rotation = Rotation.from_quat(state[[4, 5, 6, 3]])
    center_world = state[:3] + rotation.apply(center_local)
    velocity = state[7:10] + np.cross(state[10:13], center_world-com_position)
    # 与 PlanarBaseController 一致：水平 yaw frame，不将 roll/pitch 当平面 yaw。
    w, x, y, z = state[3:7]
    yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c*velocity[0]+s*velocity[1], -s*velocity[0]+c*velocity[1], state[12]])


def wheel_rates(velocity, positions_xy, radii):
    """输出绕各轮局部 +Y 的 rad/s；positions_xy 相对轮矩形中心。"""
    vx, vy, wz = velocity
    x, y = np.asarray(positions_xy).T
    return (vx + ROLLER_COEFFICIENTS*vy + (-y+ROLLER_COEFFICIENTS*x)*wz)/radii


class MecanumWheelVisuals:
    def __init__(self, stage, wheel_paths, root='/World/Robot/base_footprint'):
        self.angles = np.zeros(4)
        self.rates = np.zeros(4)
        self.velocity = np.zeros(3)
        self.ops, self.initial = [], []
        group = stage.GetPrimAtPath(root+'/visuals')
        if not group.IsValid() or set(wheel_paths) != set(WHEEL_NAMES):
            raise ValueError('B1 requires the four named wheel visuals and support cylinders')
        cache = UsdGeom.XformCache()
        inverse = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root)).GetInverse()
        positions, radii = [], []
        for name in WHEEL_NAMES:
            visual = stage.GetPrimAtPath(root+'/visuals/'+name)
            if not visual.IsValid():
                raise ValueError('Missing wheel visual: '+name)
            matrix = cache.GetLocalToWorldTransform(visual)*inverse
            # 当前 mesh 的原点即轮心、局部 +Y 即轴向；模型变更时必须重新核查。
            if not np.allclose(np.array(matrix)[:3, :3], np.eye(3), atol=1e-6):
                raise ValueError('Wheel visual installation axes changed: '+name)
            for prim in Usd.PrimRange(visual, Usd.TraverseInstanceProxies()):
                if any('physics' in s.lower() or 'physx' in s.lower() for s in prim.GetAppliedSchemas()):
                    raise ValueError('Physics schema inside wheel visual: '+str(prim.GetPath()))
            collider = stage.GetPrimAtPath(wheel_paths[name])
            if not collider.IsA(UsdGeom.Cylinder) or not collider.HasAPI(UsdPhysics.CollisionAPI):
                raise ValueError('Wheel support must remain a physical Cylinder')
            cm = cache.GetLocalToWorldTransform(collider)*inverse
            axis = 'XYZ'.index(str(UsdGeom.Cylinder(collider).GetAxisAttr().Get()))
            if not (np.allclose(cm.ExtractTranslation(), matrix.ExtractTranslation(), atol=1e-5)
                    and np.allclose(np.abs(np.array(cm)[axis, :3]), [0, 1, 0], atol=1e-6)):
                raise ValueError('Visual/collider wheel center or axis mismatch: '+name)
            positions.append(np.array(matrix.ExtractTranslation()))
            radii.append(UsdGeom.Cylinder(collider).GetRadiusAttr().Get())
        positions = np.asarray(positions)
        self.center_local = positions.mean(0)
        self.positions_xy = (positions-self.center_local)[:, :2]
        self.radii = np.asarray(radii)
        if not (np.allclose(self.positions_xy, [[.186,.239],[.186,-.239],[-.186,.239],[-.186,-.239]], atol=1e-5)
                and np.allclose(self.radii, .0753, atol=1e-6)):
            raise ValueError('Wheel geometry changed; re-audit B1 roller convention')
        # 仅解除运行中视觉分支的 instanceable，允许编辑其子 Xform；不落盘、不碰 Collision。
        group.SetInstanceable(False)
        for name in WHEEL_NAMES:
            visual = UsdGeom.Xformable(stage.GetPrimAtPath(root+'/visuals/'+name))
            self.initial.append(visual.GetLocalTransformation())
            self.ops.append(visual.MakeMatrixXform())
        self.reset()

    def reset(self):
        self.angles[:] = 0.
        self.rates[:] = 0.
        self.velocity[:] = 0.
        for op, matrix in zip(self.ops, self.initial):
            op.Set(matrix)

    def update(self, robot, dt):
        self.velocity = center_planar_velocity(robot.data.root_state_w[0].detach().cpu().numpy(),
            robot.data.root_com_pos_w[0].detach().cpu().numpy(), self.center_local)
        self.advance(self.velocity, dt)

    def advance(self, velocity, dt):
        if not np.isfinite(velocity).all() or not np.isfinite(dt) or dt < 0:
            raise ValueError('Invalid visual velocity or timestep')
        self.rates = wheel_rates(velocity, self.positions_xy, self.radii)
        # 仅视觉层去除静止 solver 微小噪声；1e-3 rad/s ≈ 0.0753 mm/s 轮缘速度。
        self.rates[np.abs(self.rates) < 1e-3] = 0.
        self.angles = (self.angles + self.rates*dt + np.pi) % (2*np.pi) - np.pi
        for angle, op, initial in zip(self.angles, self.ops, self.initial):
            spin = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 1, 0), float(np.rad2deg(angle))))
            op.Set(spin*initial)
