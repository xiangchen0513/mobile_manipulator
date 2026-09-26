"""Explicit standalone xArm initialization/reset using Isaac Lab Articulation API.

Call after sim.reset() has initialized the articulation, and after any caller
root/gripper reset. This writes only arm state/targets, never gains or geometry.
"""
from dataclasses import dataclass
import torch
from mobile_manipulator.config import ARM_CONTROL_CFG, ArmControlCfg

POSE_ATOL = 1e-6  # rad; observed config -> float32 error is < 2.5e-8 rad
POSE_RTOL = 1e-6


def verify_arm_state(actual, configured, label='joint position'):
    """Reject genuine initialization errors; tolerate float32 quantization."""
    expected = configured.to(device=actual.device, dtype=actual.dtype)
    if actual.shape != expected.shape or not torch.allclose(actual, expected, atol=POSE_ATOL, rtol=POSE_RTOL):
        error = (actual-expected).detach().cpu().tolist() if actual.shape == expected.shape else 'shape mismatch'
        raise ValueError(f'Arm initialization {label} mismatch\nConfigured: {expected.detach().cpu().tolist()}\n'
                         f'Actual: {actual.detach().cpu().tolist()}\nError: {error}\n'
                         f'Tolerance: atol={POSE_ATOL}, rtol={POSE_RTOL}')


@dataclass
class AppliedArmInitialState:
    joint_ids: list[int]
    position: torch.Tensor
    velocity: torch.Tensor
    verification: dict


def apply_configured_arm_initial_state(robot, arm_cfg: ArmControlCfg = ARM_CONTROL_CFG, env_ids=None):
    """Apply configured q and zero qd, verify PhysX readback, flush identical hold.

    Returned position is built from config, never from measured joint positions.
    Optional env_ids selects articulation instances; other joints/states remain
    untouched. Caller establishes any non-arm target buffers before this call.
    """
    if not robot.is_initialized:
        raise RuntimeError('Initialize simulation/articulation before applying arm state')
    joint_ids, names = robot.find_joints(list(arm_cfg.joint_names), preserve_order=True)
    if names != list(arm_cfg.joint_names) or len(set(joint_ids)) != 6:
        raise ValueError(f'Unexpected arm joint mapping: names={names}, indices={joint_ids}')
    selected = (torch.arange(robot.num_instances, device=robot.device) if env_ids is None
                else torch.as_tensor(env_ids, dtype=torch.long, device=robot.device))
    if selected.ndim != 1 or not len(selected) or len(selected.unique()) != len(selected):
        raise ValueError('env_ids must be a nonempty 1-D selection without duplicates')
    if bool(((selected < 0) | (selected >= robot.num_instances)).any()):
        raise ValueError('env_ids outside articulation instance range')
    q = torch.tensor(arm_cfg.initial_joint_pos, dtype=robot.data.default_joint_pos.dtype,
                     device=robot.device).expand(len(selected), -1).clone()
    qd = torch.zeros_like(q)
    verify_arm_state(robot.data.default_joint_pos[selected][:, joint_ids], q, 'default buffer')
    robot.write_joint_state_to_sim(q, qd, joint_ids=joint_ids, env_ids=selected)
    robot.update(0.0)
    # Read the actual PhysX state, not just the data buffers updated by the writer.
    actual = robot.root_physx_view.get_dof_positions().to(robot.device)[selected][:, joint_ids]
    actual_qd = robot.root_physx_view.get_dof_velocities().to(robot.device)[selected][:, joint_ids]
    verify_arm_state(actual, q)
    verify_arm_state(actual_qd, qd, 'joint velocity')
    robot.set_joint_position_target(q, joint_ids=joint_ids, env_ids=selected)
    robot.set_joint_velocity_target(qd, joint_ids=joint_ids, env_ids=selected)
    robot.write_data_to_sim()
    target = robot.root_physx_view.get_dof_position_targets().to(robot.device)[selected][:, joint_ids]
    verify_arm_state(target, q, 'hold target')
    exact_config = torch.tensor(arm_cfg.initial_joint_pos, dtype=torch.float64, device=robot.device)
    verification = dict(joint_names=names, joint_ids=joint_ids, env_ids=selected.cpu().tolist(),
        configured_rad=list(arm_cfg.initial_joint_pos), actual_rad=actual.cpu().tolist(),
        target_rad=target.cpu().tolist(), velocity_rad_s=actual_qd.cpu().tolist(),
        max_initial_error_rad=float((actual.double()-exact_config).abs().max()),
        max_initial_velocity_rad_s=float(actual_qd.abs().max()), atol=POSE_ATOL, rtol=POSE_RTOL)
    return AppliedArmInitialState(joint_ids, q, qd, verification)
