"""实际 collider 的保守局部 OBB、三维 SAT 净空与 URDF FK；不写入仿真。"""
from itertools import product
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.scene.contact_observation import robot_group


def pose_matrix(position, quaternion_wxyz):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(np.asarray(quaternion_wxyz)[[1,2,3,0]]).as_matrix()
    matrix[:3, 3] = position
    return matrix


def collect_collision_geometry(stage):
    """显式 primitive/mesh 和 mesh-merge collection；严格排除 visual。"""
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
    cache = UsdGeom.XformCache()
    prims = list(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
    rows = []
    for prim in prims:
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        enabled = bool(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())
        owner = prim
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        body = owner.GetName() if owner else None
        row = dict(path=str(prim.GetPath()), type=prim.GetTypeName(), enabled=enabled,
                   body=body, body_path=str(owner.GetPath()) if owner else None,
                   group=robot_group(str(prim.GetPath())), merged_meshes=[],
                   approximation=None, contact_offset_m=None, rest_offset_m=None)
        mesh_api = UsdPhysics.MeshCollisionAPI(prim)
        if mesh_api: row['approximation'] = mesh_api.GetApproximationAttr().Get()
        physx_api = PhysxSchema.PhysxCollisionAPI(prim)
        if physx_api:
            for name,value in (('contact_offset_m',physx_api.GetContactOffsetAttr().Get()),
                               ('rest_offset_m',physx_api.GetRestOffsetAttr().Get())):
                row[name] = value if value is None or np.isfinite(value) else 'PhysX automatic default (USD -Inf sentinel)'
        shapes = [prim]
        merge = PhysxSchema.PhysxMeshMergeCollisionAPI(prim)
        if merge:
            query = merge.GetCollisionMeshesCollectionAPI().ComputeMembershipQuery()
            shapes = [p for p in prims if p.IsA(UsdGeom.Mesh) and query.IsPathIncluded(p.GetPath())]
            row['merged_meshes'] = [str(p.GetPath()) for p in shapes]
        vertices = []
        for shape in shapes:
            points = None
            if shape.IsA(UsdGeom.Mesh):
                points = np.asarray(UsdGeom.Mesh(shape).GetPointsAttr().Get(), dtype=float)
            elif shape.IsA(UsdGeom.Cube):
                half = float(UsdGeom.Cube(shape).GetSizeAttr().Get()) / 2
                points = np.asarray(list(product((-half, half), repeat=3)))
            elif shape.IsA(UsdGeom.Cylinder):
                cylinder = UsdGeom.Cylinder(shape)
                # circumscribed 32-gon 保守包含真实圆柱，随后取局部 OBB。
                radius = float(cylinder.GetRadiusAttr().Get()) / np.cos(np.pi/32)
                half = float(cylinder.GetHeightAttr().Get()) / 2
                axis = str(cylinder.GetAxisAttr().Get()); index = 'XYZ'.index(axis)
                others = [i for i in range(3) if i != index]
                points = np.zeros((64,3))
                for i, (angle, z) in enumerate(product(np.arange(32)*2*np.pi/32, (-half, half))):
                    points[i,index] = z
                    points[i,others] = radius*np.array([np.cos(angle), np.sin(angle)])
            if points is None or not points.size:
                continue
            transform = np.asarray(cache.GetLocalToWorldTransform(shape)).T
            if owner:
                transform = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(owner)).T) @ transform
            vertices.append(points @ transform[:3,:3].T + transform[:3,3])
        if vertices:
            vertices = np.concatenate(vertices)
            row['local_min'] = vertices.min(axis=0).tolist()
            row['local_max'] = vertices.max(axis=0).tolist()
            row['bounds_frame'] = 'rigid_body' if owner else 'world'
        elif enabled and not prim.IsA(UsdGeom.Plane):
            raise RuntimeError(f'Unmodelled enabled collider: {prim.GetPath()} {prim.GetTypeName()}')
        rows.append(row)
    return rows


def world_box(shape, bodies):
    lo, hi = np.asarray(shape['local_min']), np.asarray(shape['local_max'])
    matrix = bodies[shape['body']] if shape['body'] else np.eye(4)
    return matrix[:3,:3] @ ((lo+hi)/2) + matrix[:3,3], matrix[:3,:3], (hi-lo)/2


def box_separation(first, second):
    """15-axis SAT。正值是可靠 Euclidean clearance 下界；非正值仅为保守 OBB overlap。"""
    c1, r1, h1 = first; c2, r2, h2 = second
    axes = np.concatenate([r1.T, r2.T, np.cross(r1.T[:,None,:], r2.T[None,:,:]).reshape(-1,3)])
    norm = np.linalg.norm(axes, axis=1)
    axes = axes[norm > 1e-10] / norm[norm > 1e-10,None]
    gaps = np.abs(axes @ (c2-c1)) - np.abs(axes @ r1) @ h1 - np.abs(axes @ r2) @ h2
    return float(gaps.max())


def clearance(shapes, bodies, *, groups=('base','arm','gripper'), obstacles=('Table',)):
    robots = [s for s in shapes if s['enabled'] and s['group'] in groups and 'local_min' in s]
    static = [s for s in shapes if s['enabled'] and 'local_min' in s and
              any(s['path'].startswith('/World/Scene/'+name+'/') or s['path'].startswith('/World/Scene/'+name+'/geometry') for name in obstacles)]
    result = dict(clearance_lower_bound_m=None, conservative_overlap=False, pair=None)
    for robot in robots:
        a = world_box(robot, bodies)
        for obstacle in static:
            gap = box_separation(a, world_box(obstacle, bodies))
            if result['clearance_lower_bound_m'] is None or gap < result['clearance_lower_bound_m']:
                result.update(clearance_lower_bound_m=gap, pair=[robot['path'], obstacle['path']])
            result['conservative_overlap'] |= gap <= 0.
    return result


def joint_margins(q, limits, names):
    q, limits = np.asarray(q), np.asarray(limits)
    margins = np.minimum(q-limits[:,0], limits[:,1]-q)
    return [dict(joint=name, q_rad=float(value), q_deg=float(np.rad2deg(value)),
                 lower_rad=float(bounds[0]), upper_rad=float(bounds[1]),
                 lower_deg=float(np.rad2deg(bounds[0])), upper_deg=float(np.rad2deg(bounds[1])),
                 nearest_margin_rad=float(margin), nearest_margin_deg=float(np.rad2deg(margin)))
            for name,value,bounds,margin in zip(names,q,limits,margins)]


class UrdfBodyPoses:
    """读取已有全机器人 URDF；离线 forward kinematics，不求新 IK。"""
    def __init__(self, path):
        self.joints = []
        for joint in ET.parse(path).getroot().findall('joint'):
            origin = joint.find('origin'); axis = joint.find('axis')
            xyz = np.fromstring(origin.get('xyz','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.get('rpy','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            vector = np.fromstring(axis.get('xyz','1 0 0'),sep=' ') if axis is not None else np.array([1.,0,0])
            self.joints.append((joint.find('parent').get('link'),joint.find('child').get('link'),
                                joint.get('name'),joint.get('type'),xyz,rpy,vector))

    def evaluate(self, root_matrix, joint_positions):
        poses = {'base_footprint': root_matrix}; remaining = self.joints.copy()
        while remaining:
            next_remaining = []
            for parent,child,name,kind,xyz,rpy,axis in remaining:
                if parent not in poses:
                    next_remaining.append((parent,child,name,kind,xyz,rpy,axis)); continue
                local = np.eye(4); local[:3,3] = xyz
                rotation = Rotation.from_euler('xyz',rpy)
                if kind != 'fixed':
                    rotation *= Rotation.from_rotvec(axis/np.linalg.norm(axis)*joint_positions.get(name,0.))
                local[:3,:3] = rotation.as_matrix(); poses[child] = poses[parent] @ local
            if len(next_remaining) == len(remaining):
                raise RuntimeError('URDF tree could not be resolved from base_footprint')
            remaining = next_remaining
        return poses
