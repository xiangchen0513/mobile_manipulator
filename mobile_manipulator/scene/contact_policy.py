"""实体语义与接触决策；纯 Python，不推断颜色、物理属性或坐标。"""
from dataclasses import asdict, dataclass
from enum import Enum


class EntityRole(str, Enum):
    ROBOT = 'Robot'
    FIXTURE = 'Fixture'
    OBJECT = 'Object'
    GROUND = 'Ground'
    UNKNOWN = 'Unknown'


def under(path, root):
    return path == root or path.startswith(root + '/')


def robot_group(path, root='/World/Robot'):
    if not under(path, root):
        return None
    body = path[len(root):].strip('/').split('/')[0]
    if body in tuple(f'xarm_link{i}' for i in range(1, 7)):
        # link6 的实际合并 collider 包含腕部、夹爪外壳和相机挂载。
        return 'arm'
    if body.startswith('xarm_'):
        return 'gripper'
    return 'base'


@dataclass(frozen=True)
class ColliderIdentity:
    path: str
    entity_path: str | None
    role: EntityRole
    robot_group: str | None = None


class EntityRoleResolver:
    def __init__(self, entities=(), *, robot_path='/World/Robot', ground_path='/World/Ground'):
        entries = [(robot_path, EntityRole.ROBOT), (ground_path, EntityRole.GROUND), *entities]
        self.entities = {}
        for path, role in entries:
            if not isinstance(path, str) or not path.startswith('/') or path.endswith('/') or any(
                    p in ('', '.', '..') for p in path.split('/')[1:]):
                raise ValueError('Invalid entity prim path: ' + repr(path))
            role = EntityRole(role)
            for root, required in ((robot_path, EntityRole.ROBOT), (ground_path, EntityRole.GROUND)):
                if under(path, root) and role != required:
                    raise ValueError('Cannot override Robot/Ground subtree role: ' + path)
            if path in self.entities and self.entities[path] != role:
                raise ValueError('Conflicting entity roles: ' + path)
            self.entities[path] = role

    @classmethod
    def for_scene(cls, cfg):
        return cls(cfg.entity_roles if cfg is not None else ())

    def resolve(self, path):
        if not isinstance(path, str) or not path.startswith('/') or any(
                p in ('', '.', '..') for p in path.split('/')[1:]):
            return ColliderIdentity(str(path), None, EntityRole.UNKNOWN)
        roots = [root for root in self.entities if under(path, root)]
        if not roots:
            return ColliderIdentity(path, None, EntityRole.UNKNOWN)
        root = max(roots, key=len)
        role = self.entities[root]
        return ColliderIdentity(path, root, role,
                                robot_group(path, root) if role == EntityRole.ROBOT else None)

    def require_unambiguous_body(self, collider_paths):
        """Tensor 只有 body/filter 身份；混合角色不得通过一个安全代表 collider 放行。"""
        identities = [self.resolve(p) for p in collider_paths]
        if len({(x.entity_path, x.role) for x in identities}) > 1:
            raise ValueError('Ambiguous rigid-body entity roles: ' + repr(list(collider_paths)))


@dataclass(frozen=True)
class ContactDecision:
    entities: tuple[ColliderIdentity, ...]
    shared_stop: bool
    base_filter: bool
    reason: str
    task_event: str | None = None
    self_collision_deferred: bool = False

    def snapshot(self):
        return asdict(self)


class ContactPolicy:
    def __init__(self, roles=None, support_colliders=()):
        self.roles = roles if roles is not None else EntityRoleResolver()
        self.support_colliders = frozenset(support_colliders)

    def evaluate(self, pair):
        # 缺失 collider identity 无法证明合法；不得相信外部提供的 category/decision。
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return ContactDecision((), True, True, 'unresolved_contact_identity')
        identities = tuple(self.roles.resolve(p) for p in pair)
        robots = [x for x in identities if x.role == EntityRole.ROBOT]
        roles = {x.role for x in identities}
        if len(robots) == 2:
            return ContactDecision(identities, False, False, 'self_collision_deferred',
                                   self_collision_deferred=True)
        if robots:
            robot = robots[0]
            other = next(x for x in identities if x is not robot)
            if other.role == EntityRole.OBJECT:
                return ContactDecision(identities, False, False, 'robot_object', 'robot_object_contact')
            if other.role == EntityRole.GROUND and robot.path in self.support_colliders:
                return ContactDecision(identities, False, False, 'wheel_support')
            reason = {EntityRole.FIXTURE: 'robot_fixture', EntityRole.GROUND: 'non_support_ground'}.get(
                other.role, 'robot_unknown')
            return ContactDecision(identities, robot.robot_group in ('arm', 'gripper'), True, reason)
        event = ('object_object_contact' if roles == {EntityRole.OBJECT} else
                 'object_fixture_contact' if roles == {EntityRole.OBJECT, EntityRole.FIXTURE} else None)
        return ContactDecision(identities, False, False, 'no_robot_contact', event)
