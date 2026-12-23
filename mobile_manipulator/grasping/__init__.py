"""抓取生成、坐标适配、在线诊断与候选库能力包（延迟导出，杜绝任意导入顺序下的循环依赖）。"""
from __future__ import annotations

from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    'BasePoseEvaluationRecord': ('mobile_manipulator.grasping.candidate_store', 'BasePoseEvaluationRecord'),
    'GraspCandidateIntrinsicRecord': ('mobile_manipulator.grasping.candidate_store', 'GraspCandidateIntrinsicRecord'),
    'GraspCandidateStore': ('mobile_manipulator.grasping.candidate_store', 'GraspCandidateStore'),
    'make_base_pose_key': ('mobile_manipulator.grasping.candidate_store', 'make_base_pose_key'),
    'CachedProposalsGenerator': ('mobile_manipulator.grasping.generators', 'CachedProposalsGenerator'),
    'CenteredAnalyticalGraspGenerator': ('mobile_manipulator.grasping.generators', 'CenteredAnalyticalGraspGenerator'),
    'GRASP_GENERATION_CATEGORY': ('mobile_manipulator.grasping.generators', 'GRASP_GENERATION_CATEGORY'),
    'OffCenterAnalyticalGraspGenerator': ('mobile_manipulator.grasping.generators', 'OffCenterAnalyticalGraspGenerator'),
    'create_grasp_generator': ('mobile_manipulator.grasping.generators', 'create_grasp_generator'),
    'make_grasp_generator': ('mobile_manipulator.grasping.generators', 'make_grasp_generator'),
    'AdaptedGraspCandidate': ('mobile_manipulator.grasping.interface', 'AdaptedGraspCandidate'),
    'FourStageEvaluationResult': ('mobile_manipulator.grasping.interface', 'FourStageEvaluationResult'),
    'GRIPPER_CONVENTIONS': ('mobile_manipulator.grasping.interface', 'GRIPPER_CONVENTIONS'),
    'GraspCandidateProposal': ('mobile_manipulator.grasping.interface', 'GraspCandidateProposal'),
    'GraspGeneratorProtocol': ('mobile_manipulator.grasping.interface', 'GraspGeneratorProtocol'),
    'GraspObservationInput': ('mobile_manipulator.grasping.interface', 'GraspObservationInput'),
    'GripperConvention': ('mobile_manipulator.grasping.interface', 'GripperConvention'),
    'GripperFrameAdapter': ('mobile_manipulator.grasping.interface', 'GripperFrameAdapter'),
    'PlannedProposalItem': ('mobile_manipulator.grasping.interface', 'PlannedProposalItem'),
    'build_online_held_proxy_from_points': ('mobile_manipulator.grasping.interface', 'build_online_held_proxy_from_points'),
    'evaluate_proposals_four_stages': ('mobile_manipulator.grasping.interface', 'evaluate_proposals_four_stages'),
    'compute_online_grasp_diagnostics': ('mobile_manipulator.grasping.online_diagnostics', 'compute_online_grasp_diagnostics'),
    'GRASP_SELECTION_CATEGORY': ('mobile_manipulator.grasping.selection', 'GRASP_SELECTION_CATEGORY'),
}


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    import importlib
    mod = importlib.import_module(spec[0])
    val = getattr(mod, spec[1])
    globals()[name] = val
    return val


__all__ = sorted(_EXPORTS.keys())
