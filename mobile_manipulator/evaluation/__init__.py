"""离线评测、真值几何复核与物理接触审计包（严禁在线决策路径导入）。"""
from mobile_manipulator.evaluation.catalog import EVALUATION_VIZ_CATEGORY
from mobile_manipulator.evaluation.compound_geom_eval import (
    CompoundGeomEvalResult,
    ExactObjectGeometry,
    GEOM_EVAL_V2_VERSION,
    evaluate_candidate_compound_geom,
    load_exact_object_geometry,
    signed_distance_box_to_geom,
)
from mobile_manipulator.evaluation.contact_audit import (
    PHASE_CONTACT_AUDITOR_ORIGIN,
    PHASE_CONTACT_AUDITOR_VERSION,
    PhaseContactAuditor,
)
from mobile_manipulator.evaluation.offline_diagnostics import compute_offline_gt_grasp_diagnostics
from mobile_manipulator.evaluation.replay import (
    OfflineGtCase,
    load_offline_gt_case,
    replay_case_methods,
    save_observation_case,
)

__all__ = [
    'CompoundGeomEvalResult',
    'EVALUATION_VIZ_CATEGORY',
    'ExactObjectGeometry',
    'GEOM_EVAL_V2_VERSION',
    'OfflineGtCase',
    'PHASE_CONTACT_AUDITOR_ORIGIN',
    'PHASE_CONTACT_AUDITOR_VERSION',
    'PhaseContactAuditor',
    'compute_offline_gt_grasp_diagnostics',
    'evaluate_candidate_compound_geom',
    'load_exact_object_geometry',
    'load_offline_gt_case',
    'replay_case_methods',
    'save_observation_case',
    'signed_distance_box_to_geom',
]
