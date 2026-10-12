"""Small PhysX tensor adapter for the existing contact-report consumers.

GPU views expose body/filter contacts, not collider handles. Single-collider
bodies resolve exactly; merged root ground support is associated conservatively
with the existing wheel bounds. Ambiguous root contacts remain unsafe.
"""
from collections import defaultdict
from types import SimpleNamespace
import numpy as np
import carb
import omni.physics.tensors as tensors
from omni.physx.bindings._physx import ContactEventType
from pxr import PhysicsSchemaTools, UsdUtils
from mobile_manipulator.scene.collision_geometry import collect_collision_geometry, world_box
from mobile_manipulator.scene.contact_policy import EntityRoleResolver

# Adapter readback capacity, NOT a PhysX scene/contact-buffer tuning parameter.
MAX_CONTACT_POINTS = 512
SUPPORT_ASSOCIATION_TOL_M = .002


class GpuContactReports:
    def __init__(self, stage, robot, support_colliders, *, roles=None):
        self.robot = robot
        self.support = set(support_colliders)
        self.shapes = [s for s in collect_collision_geometry(stage) if s['enabled']]
        self.by_body = defaultdict(list)
        for shape in self.shapes:
            if shape['body']:
                self.by_body[shape['body_path']].append(shape)
        roles = roles if roles is not None else EntityRoleResolver()
        for shapes in self.by_body.values():
            if not shapes[0]['group']:
                roles.require_unambiguous_body([s['path'] for s in shapes])
        # GPU filtering supports rigid-body paths for dynamic bodies, whereas
        # collider paths remain valid for the static scene geometry.
        self.filter_colliders = {(s['body_path'] or s['path']): s['path']
                                 for s in self.shapes if not s['group']}
        filters = list(self.filter_colliders)
        sensors = ['/World/Robot/'+name for name in robot.body_names]
        sensors.extend(body for body, shapes in self.by_body.items() if not shapes[0]['group'])
        self.sim_view = tensors.create_simulation_view('torch')
        self.sim_view.set_subspace_roots('/')
        self.view = self.sim_view.create_rigid_contact_view(
            sensors, [filters]*len(sensors), max_contact_data_count=MAX_CONTACT_POINTS)
        self.previous = set()
        self.stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()

    def _collider(self, body, obstacle, point, poses, normal, separation):
        shapes = self.by_body[body]
        if len(shapes) == 1:
            return shapes[0]['path'], 'single_body_collider'
        # Only classify ground support when a point is uniquely inside a known
        # wheel's conservative bounds. Other/ambiguous contacts use a non-wheel
        # representative, so classify_contact keeps robot_ground unsafe.
        if obstacle.startswith('/World/Ground/'):
            candidates = []
            for shape in shapes:
                if shape['path'] not in self.support:
                    continue
                center, rotation, half = world_box(shape, poses)
                # PhysX reports the contact midpoint; separated speculative
                # contacts lie between the two surfaces. Test both reported
                # surface endpoints, without enlarging wheel bounds.
                endpoints = [point, point+normal*separation/2, point-normal*separation/2]
                if any(np.all(np.abs(rotation.T @ (p-center)) <= half+SUPPORT_ASSOCIATION_TOL_M)
                       for p in endpoints):
                    candidates.append(shape['path'])
            if len(candidates) == 1:
                return candidates[0], 'unique_geometry_support'
        return next(s['path'] for s in shapes if s['path'] not in self.support), 'body_representative'

    def poll(self, dt, poses):
        force, points, normals, separation, counts, starts = self.view.get_contact_data(dt)
        counts, starts = counts.cpu().numpy(), starts.cpu().numpy()
        if int(counts.sum()) >= MAX_CONTACT_POINTS:
            raise RuntimeError('GPU contact readback capacity exhausted; stop rather than drop safety contacts')
        arrays = [a.detach().cpu().numpy() for a in (force, points, normals, separation)]
        rows = defaultdict(list)
        identity = {}
        for i, body in enumerate(self.view.sensor_paths):
            for j, obstacle in enumerate(self.view.filter_paths[i]):
                # 普通动态物品也参与任务事件采样；跳过同一 rigid body 的自身 filter。
                if body == obstacle:
                    continue
                obstacle = self.filter_colliders[obstacle]
                offset, count = int(starts[i, j]), int(counts[i, j])
                for k in range(offset, offset+count):
                    f, p, n, s = (a[k] for a in arrays)
                    if not all(np.isfinite(a).all() for a in (f, p, n, s)):
                        raise RuntimeError('Non-finite GPU contact data')
                    collider, resolution = self._collider(body, obstacle, p, poses, n, float(s[0]))
                    pair = (collider, obstacle)
                    identity[pair] = (body, resolution)
                    rows[pair].append(SimpleNamespace(position=carb.Float3(*map(float, p)),
                        normal=carb.Float3(*map(float, n)), separation=float(s[0]),
                        impulse=carb.Float3(*map(float, n*float(f[0])*dt))))
        headers, data = [], []
        current = set(rows)
        for pair in sorted(current | self.previous):
            contacts = rows.get(pair, [])
            body, resolution = identity.get(pair, ('', 'lost'))
            headers.append(SimpleNamespace(
                collider0=PhysicsSchemaTools.sdfPathToInt(pair[0]),
                collider1=PhysicsSchemaTools.sdfPathToInt(pair[1]),
                actor0=PhysicsSchemaTools.sdfPathToInt(body or pair[0]),
                actor1=PhysicsSchemaTools.sdfPathToInt(pair[1]), stage_id=self.stage_id,
                type=(ContactEventType.CONTACT_LOST if pair not in current else
                      ContactEventType.CONTACT_PERSIST if pair in self.previous else ContactEventType.CONTACT_FOUND),
                num_contact_data=len(contacts), contact_data_offset=len(data),
                source='GPU_CONTACT_TENSOR', sensor_body=body, identity_resolution=resolution))
            data.extend(contacts)
        self.previous = current
        return headers, data

    def clear(self):
        self.previous.clear()
