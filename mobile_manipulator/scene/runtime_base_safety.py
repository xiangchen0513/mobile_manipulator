"""首次真实接触后过滤 root planar velocity；不改物理、不规划路径。"""
import numpy as np

from mobile_manipulator.scene.collision_geometry import (
    collect_collision_geometry, world_box, box_separation, clearance)


NEAR_DISTANCE_M = .04
NEAR_SURFACE_SPEED_M_S = .02
REARM_CLEARANCE_M = .005
SAFETY_PROFILES = ('manual_safe', 'task', 'legacy')


def filter_contact_command(command_world, constraints, com_xy):
    """outward normal 指向 robot；平移只去掉 inward 分量，yaw 单独保守过滤。"""
    result = np.asarray(command_world, dtype=float).copy()
    normals = []
    for point, outward in constraints:
        n = np.asarray(outward[:2], dtype=float)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue  # 竖直接触法向不约束 planar translation。
        n /= norm
        r = np.asarray(point[:2])-com_xy
        yaw_coefficient = float(n @ np.array([-r[1], r[0]]))
        if yaw_coefficient*result[2] < -1e-8:
            result[2] = 0.
        normals.append(n)
    # 多 contact 的投影可能相互影响；最终检查不通过时仅保守清零平移。
    for _ in range(8):
        for n in normals:
            inward = float(n @ result[:2])
            if inward < 0:
                result[:2] -= inward*n
    if any(n @ result[:2] < -1e-8 for n in normals):
        result[:2] = 0.
    return result


class RuntimeBaseSafety:
    """少量 collider/contact 状态；正常接近不设固定位置禁区。"""
    def __init__(self, stage, observer, *, profile='manual_safe'):
        if profile not in SAFETY_PROFILES:
            raise ValueError(f'Unknown safety profile: {profile!r}')
        self.profile = profile
        self.observer = observer
        self.shapes = collect_collision_geometry(stage)
        self.by_path = {s['path']: s for s in self.shapes}
        self.latches = {}
        self.events = []
        self.active_seen = set()
        self.block_logged = False
        self.last = dict(triggered=False)

    def clear(self):
        self.latches.clear(); self.events.clear(); self.active_seen.clear()
        self.block_logged = False
        self.last = dict(triggered=False)

    def _log(self, event):
        if len(self.events) < 200:
            self.events.append(event)
        print('[COLLISION] '+event['event']+' '+event.get('category','')+' '+str(event.get('pair','')),flush=True)

    def observe(self, bodies, command_body, base_pose):
        """在 sim.step/update 后调用；返回是否首次接触，需要立即零命令。"""
        active = set(self.observer.active_details)
        for pair in self.active_seen-active:
            self._log(dict(event='CONTACT END',pair=list(pair)))
        first = False
        for pair,row in self.observer.active_details.items():
            if pair not in self.active_seen:
                first = True
                self._log(dict(event='CONTACT START',category=row['category'],pair=list(pair),
                    base_pose=base_pose,command_before_contact=list(command_body),
                    contacts=row['contacts']))
            constraints = []
            robot = next(p for p in pair if p.startswith('/World/Robot/'))
            obstacle = next(p for p in pair if p != robot)
            a,b = self.by_path[robot],self.by_path[obstacle]
            if 'local_min' in b:
                direction = world_box(a,bodies)[0]-world_box(b,bodies)[0]
            else:
                direction = np.array([0.,0.,1.])
            for contact in row['contacts']:
                normal = np.asarray(contact['normal'])
                if normal @ direction < 0: normal = -normal
                constraints.append((contact['position'],normal.tolist()))
            self.latches[pair] = constraints
        self.active_seen = active
        for pair in list(self.latches):
            if pair in active: continue
            a,b = (self.by_path[p] for p in pair)
            if any('local_min' not in shape for shape in (a,b)) or box_separation(world_box(a,bodies),world_box(b,bodies)) > REARM_CLEARANCE_M:
                del self.latches[pair]
                self._log(dict(event='CLEAR',pair=list(pair)))
        return first

    def apply(self, command_body, yaw, bodies, com_xy):
        requested = np.asarray(command_body,dtype=float)
        c,s = np.cos(yaw),np.sin(yaw)
        rotation = np.array([[c,-s],[s,c]])
        world = np.r_[rotation @ requested[:2],requested[2]]
        constraints = [item for values in self.latches.values() for item in values]
        filtered = filter_contact_command(world,constraints,com_xy)
        blocked = not np.allclose(world,filtered,atol=1e-8,rtol=0)
        if blocked and not self.block_logged:
            self._log(dict(event='base penetrating command blocked',
                           requested_body=requested.tolist()))
        self.block_logged = blocked
        # 接近 collider 时限速，而非在接触前停车；保留真实 FIRST CONTACT。
        obstacles = ('Table','Occluder')
        distance = clearance(self.shapes,bodies,obstacles=obstacles)['clearance_lower_bound_m']
        limited = False
        if self.profile != 'task' and distance is not None and distance < NEAR_DISTANCE_M:
            radius = max(np.linalg.norm(world_box(shape,bodies)[0][:2]-com_xy)
                         +np.linalg.norm(world_box(shape,bodies)[2])
                         for shape in self.shapes if shape['group'] and 'local_min' in shape)
            surface_speed = np.linalg.norm(filtered[:2])+abs(filtered[2])*radius
            if surface_speed > NEAR_SURFACE_SPEED_M_S:
                filtered *= NEAR_SURFACE_SPEED_M_S/surface_speed
                limited = True
        safe = np.r_[rotation.T @ filtered[:2],filtered[2]]
        self.last = dict(profile=self.profile,triggered=blocked,reason='contact_inward_velocity' if blocked else None,
            requested_body_command=requested.tolist(),applied_body_command=safe.tolist(),
            near_geometry_speed_limited=limited,clearance_lower_bound_m=distance,
            latched_pairs=[list(p) for p in self.latches])
        return safe,self.last
