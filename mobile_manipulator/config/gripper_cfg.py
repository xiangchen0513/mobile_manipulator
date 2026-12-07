"""夹爪统一读取入口；修改 values/gripper.yaml 的 selection.type 后重启。"""
from .yaml_loader import load_values
from .gripper_control_cfg import GRIPPER_CONTROL_CFG
from .gripper_parallel_control_cfg import PARALLEL_GRIPPER_CFG

GRIPPER_TYPES = ('legacy_g1', 'parallel')
# 用户选择：legacy_g1 为原六旋转关节模型，parallel 为简化平行模型。
GRIPPER_TYPE = load_values('gripper.yaml', {'type': str}, section='selection',
                           sections=('selection', 'legacy_g1', 'parallel'))['type']
if GRIPPER_TYPE not in GRIPPER_TYPES:
    raise ValueError(f'gripper.yaml [selection].type: expected {GRIPPER_TYPES}, got {GRIPPER_TYPE!r}')


def resolve_gripper_type(kind=None):
    kind = GRIPPER_TYPE if kind is None else kind
    if kind not in GRIPPER_TYPES:
        raise ValueError(f'Unknown gripper {kind!r}; choose from {GRIPPER_TYPES}')
    return kind


def get_gripper_cfg(kind=None):
    kind = resolve_gripper_type(kind)
    if kind == 'legacy_g1':
        return GRIPPER_CONTROL_CFG
    if kind == 'parallel':
        return PARALLEL_GRIPPER_CFG
