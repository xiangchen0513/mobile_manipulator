"""平行夹爪功能替代模型；SI 工程参数，未经真实 G2 标定。"""
from .yaml_loader import yaml_defaults, positive_fields
from dataclasses import dataclass


@dataclass(frozen=True)
@yaml_defaults('gripper.yaml', section='parallel', sections=('selection', 'legacy_g1', 'parallel'))
class ParallelGripperCfg:
    driver_joint_name: str = 'xarm_parallel_left_joint'
    follower_joint_names: tuple[str, ...] = ('xarm_parallel_right_joint',)
    q_min: float
    q_max: float
    closed_joint_position: float
    open_joint_position: float
    initial_opening: float
    open_tolerance: float
    close_tolerance: float
    # 两个夹面之间的名义净空：2 至 88 mm，每侧移动 43 mm。
    minimum_gap: float
    # 原 G1 visual 的轴对齐包络；保持网格原形，用新凸包碰撞而非旧关节机构。
    finger_size: tuple[float, float, float]
    finger_center_z: float  # 相对 xarm_link6 / 原夹爪基座
    finger_mass: float
    tcp_position: tuple[float, float, float] = (0., 0., .172)
    stiffness: float  # force Drive，N/m
    damping: float     # N s/m
    max_force: float   # 主 Drive 总广义力上限，非每个指尖力；面向现有 100 g 目标
    max_velocity: float  # m/s
    max_target_speed: float  # m/s；避免开度阶跃激发同步约束瞬态

    def __post_init__(self):
        if not 0 <= self.q_min < self.q_max:
            raise ValueError('parallel 要求 0 <= q_min < q_max')
        if not self.q_min <= self.closed_joint_position < self.open_joint_position <= self.q_max:
            raise ValueError('parallel 要求 q_min <= closed_joint_position < open_joint_position <= q_max')
        if not 0 <= self.initial_opening <= 1:
            raise ValueError('initial_opening 必须在 [0,1]；0 关闭，1 打开')
        positive_fields(self, 'open_tolerance', 'close_tolerance', 'minimum_gap', 'finger_mass',
                        'max_force', 'max_velocity', 'max_target_speed')
        positive_fields(self, 'stiffness', 'damping', allow_zero=True)
        if not all(v > 0 for v in self.finger_size):
            raise ValueError('finger_size 三个尺寸均须 > 0')

    @property
    def reset_joint_names(self):
        return (self.driver_joint_name, *self.follower_joint_names)


PARALLEL_GRIPPER_CFG = ParallelGripperCfg()
