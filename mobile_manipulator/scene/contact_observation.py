"""外部 contact 分类与观测；不定义 reward，不更改控制或物理参数。"""
from collections import Counter, deque
from .contact_policy import ContactPolicy, EntityRole, robot_group, under


UNSAFE = ('base_table', 'arm_table', 'gripper_table', 'arm_occluder',
          'gripper_occluder', 'base_occluder', 'robot_ground')
COLLISION_SIGNALS = ('robot_table_slab', 'robot_table_leg', 'robot_occluder') + tuple(
    f'{group}_table_{part}' for group in ('base', 'arm', 'gripper') for part in ('slab', 'leg'))


def table_part(pair):
    """保留原 *_table 分类，另给实际 table / shelf collider 的部件语义。"""
    for path in pair:
        if path.startswith('/World/Scene/Table/Top/') or path.startswith('/World/Scene/Shelf/Floor/'):
            return 'slab'
        if path.startswith('/World/Scene/Table/Leg_') or path.startswith('/World/Scene/Shelf/Post_'):
            return 'leg'
        if path.startswith('/World/Scene/Shelf/'):
            return 'slab'
    return None


def collision_signals(category, pair):
    if category not in UNSAFE:
        return ()
    part = table_part(pair)
    if category.endswith('_table') and part:
        return ('robot_table_' + part, category + '_' + part)
    if category.endswith('_occluder'):
        return ('robot_occluder',)
    return ()


def classify_contact(first, second, support_colliders=(), *, roles=None):
    """描述实际接触；历史类别保留，但类别不再决定 Safety Stop。"""
    robot, other = (first, second) if robot_group(first) else (second, first)
    group = robot_group(robot)
    if first.startswith('/World/Robot/') and second.startswith('/World/Robot/'):
        return 'SELF_CONTACT_DEFERRED'
    if group:
        if under(other, '/World/Scene/Target'):
            body = robot.split('/')[3]
            return 'TASK_FINGER_TARGET' if body in ('xarm_left_finger', 'xarm_right_finger') else 'ROBOT_TARGET_OTHER'
        if other.startswith('/World/Ground/'):
            return 'TASK_SUPPORT_GROUND' if robot in support_colliders else 'robot_ground'
        if other.startswith('/World/Scene/Table/'):
            return group + '_table'
        if under(other, '/World/Scene/Occluder'):
            return group + '_occluder'
        if roles is not None:
            role = roles.resolve(other).role
            if role == EntityRole.FIXTURE:
                return group + '_fixture'
            if role == EntityRole.OBJECT:
                return group + '_object'
    if any(under(p, '/World/Scene/Target') for p in (first, second)) and any(
            p.startswith('/World/Scene/Table/') for p in (first, second)):
        return 'TASK_TARGET_TABLE'
    return 'OTHER'


def enable_contact_reporting(stage):
    """必须在 sim.reset()/PhysX 初始化之前调用；不改 collider/drive/contact physics。"""
    from pxr import Usd,UsdPhysics,PhysxSchema
    paths=[]
    for prim in Usd.PrimRange.Stage(stage):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
            paths.append(str(prim.GetPath()))
    return paths


class ContactObservation:
    """直接订阅已有 PhysX report；snapshot 提供 active 与 latched 危险标志。"""
    def __init__(self, stage, support_colliders, *, robot=None, policy=None):
        from pxr import Usd, UsdPhysics, PhysxSchema
        import omni.physx
        self.support_colliders = tuple(support_colliders)
        self.policy = policy if policy is not None else ContactPolicy(support_colliders=self.support_colliders)
        self.active = {}
        self.active_details = {}
        self.pair_details = {}
        self.recent_events = deque(maxlen=128)
        self.event_sequence = 0
        self.manipulator_contact_starts = 0
        self.policy_starts = Counter()
        self.observed_categories = set()
        self.starts = Counter()
        self.ends = Counter()
        self.counts = Counter()
        self.events = []
        self.unsafe_events = []
        self.latched = set()
        self.latched_signals = set()
        self.reporting_bodies = []
        self.gpu_reports = None
        self.listeners = []
        for prim in Usd.PrimRange.Stage(stage):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                api = PhysxSchema.PhysxContactReportAPI(prim)
                if not api:
                    raise RuntimeError('Contact reporting must be enabled before PhysX initialization: '+str(prim.GetPath()))
                self.reporting_bodies.append(str(prim.GetPath()))
        if robot is not None and 'cuda' in robot.device:
            from mobile_manipulator.scene.gpu_contact_reports import GpuContactReports
            self.gpu_reports = GpuContactReports(stage, robot, support_colliders, roles=self.policy.roles)
            self.subscription = None
        else:
            self.subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._contact)

    def update(self, dt, body_poses):
        if self.gpu_reports is not None:
            headers, data = self.gpu_reports.poll(dt, body_poses)
            self._contact(headers, data)
            for callback in self.listeners:
                callback(headers, data)

    def subscribe(self, callback):
        """Same report consumers, with device-appropriate data acquisition."""
        if self.gpu_reports is None:
            import omni.physx
            return omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(callback)
        self.listeners.append(callback)
        return callback

    def rebind_physics(self, stage, robot):
        """A timeline Stop/Play rebuild invalidates PhysX tensor views."""
        if self.gpu_reports is not None:
            from mobile_manipulator.scene.gpu_contact_reports import GpuContactReports
            self.clear()
            self.gpu_reports = GpuContactReports(stage, robot, self.support_colliders, roles=self.policy.roles)

    def unsubscribe(self, callback):
        if self.gpu_reports is not None:
            self.listeners.remove(callback)

    def _contact(self, headers, data):
        from pxr import PhysicsSchemaTools
        for header in headers:
            pair = tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(v)) for v in (header.collider0, header.collider1)))
            category = classify_contact(*pair, self.support_colliders, roles=self.policy.roles)
            decision = self.policy.evaluate(pair)
            kind = str(header.type)
            if 'LOST' in kind.upper():
                if pair in self.active:
                    self.ends[category] += 1
                self.active.pop(pair, None)
                self.active_details.pop(pair, None)
                self.pair_details.pop(pair, None)
                continue
            if not header.num_contact_data:
                continue
            if pair not in self.active:
                self.starts[category] += 1
                if decision.shared_stop:
                    self.manipulator_contact_starts += 1
                for name in ('shared_stop', 'base_filter'):
                    if getattr(decision, name):
                        self.policy_starts[name] += 1
                if decision.task_event:
                    self.policy_starts[decision.task_event] += 1
            self.active[pair] = category
            self.counts[category] += 1
            row = dict(pair=list(pair), category=category, table_part=table_part(pair),
                       event_type=kind, points=int(header.num_contact_data), policy=decision.snapshot())
            if hasattr(header, 'source'):
                row.update(source=header.source, sensor_body=header.sensor_body,
                           identity_resolution=header.identity_resolution)
            def vector(v):
                return [float(v.x), float(v.y), float(v.z)]
            offset = header.contact_data_offset
            points = [dict(position=vector(p.position), normal=vector(p.normal),
                           separation_m=float(p.separation))
                      for p in data[offset:offset+header.num_contact_data]]
            row['contacts'] = points
            self.pair_details[pair] = row.copy()
            self.event_sequence += 1
            row['sequence'] = self.event_sequence
            self.recent_events.append(row)
            self.observed_categories.add(category)
            self.latched_signals.update(collision_signals(category, pair))
            if decision.base_filter:
                # Isaac Sim 4.5 ContactReportDemo 的公开数据字段；不依赖力阈值。
                self.active_details[pair] = row.copy()
                row['contacts'] = points
                self.latched.add(category)
                if len(self.unsafe_events) < 200:
                    self.unsafe_events.append(row)
            elif len(self.events) < 200:
                self.events.append(row)

    def snapshot(self):
        # 历史 named flags 仍描述接触；unsafe_collision_any 明确使用策略结果。
        result = {name: name in self.observed_categories for name in UNSAFE}
        result.update({name: name in self.latched_signals for name in COLLISION_SIGNALS})
        active_signals = {signal for pair, category in self.active.items()
                          for signal in collision_signals(category, pair)}
        active_flags = {name: name in self.active.values() for name in UNSAFE}
        active_flags.update({name: name in active_signals for name in COLLISION_SIGNALS})
        active_flags['unsafe_collision_any'] = bool(self.active_details)
        result.update(collision_any=bool(self.latched),
                      unsafe_collision_any=bool(self.latched), active_flags=active_flags,
                      active_pairs=[dict(pair=list(p), category=c, table_part=table_part(p),
                                         policy=self.policy.evaluate(p).snapshot()) for p, c in self.active.items()],
                      contact_starts=dict(self.starts), contact_ends=dict(self.ends),
                      event_counts=dict(self.counts), unsafe_events=self.unsafe_events.copy(),
                      active_contact_details=list(self.pair_details.values()),
                      recent_events=list(self.recent_events), event_sequence=self.event_sequence,
                      manipulator_contact_starts=self.manipulator_contact_starts,
                      policy_contact_starts=dict(self.policy_starts),
                      task_event_examples=self.events.copy())
        return result

    def clear(self):
        if self.gpu_reports is not None:
            self.gpu_reports.clear()
        self.active.clear(); self.counts.clear(); self.events.clear(); self.unsafe_events.clear(); self.latched.clear()
        self.active_details.clear(); self.starts.clear(); self.ends.clear()
        self.pair_details.clear(); self.recent_events.clear(); self.event_sequence = 0
        self.manipulator_contact_starts = 0
        self.policy_starts.clear(); self.observed_categories.clear()
        self.latched_signals.clear()

    def close(self):
        self.subscription = None
        self.listeners.clear()
        self.gpu_reports = None
