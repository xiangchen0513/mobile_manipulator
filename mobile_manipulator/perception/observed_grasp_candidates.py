"""兼容重导出入口：几何拟合已迁至 `perception/geometry_fit.py`，候选生成与规划管线已迁至 `grasping/observed_pipeline.py`。"""
from mobile_manipulator.contracts.gripper_geometry import (
    DEFAULT_TCP_OFFSET_Z_M,
    FINGER_PAD_BACK_Z_M,
    FINGER_PAD_HALF_WIDTH_X_M,
    FINGERTIP_Z_FROM_EEF_M,
    LINK6_COLLIDER_CENTER,
    LINK6_COLLIDER_HALF,
    LINK6_COLLIDER_LOCAL_MAX,
    LINK6_COLLIDER_LOCAL_MIN,
    MAX_SAFE_GRASP_WIDTH_M,
    PARALLEL_FINGER_MAX_GAP_M,
    compute_adaptive_pregrasp_opening,
)
from mobile_manipulator.contracts.online_geometry import (
    EstimatedObjectSpec,
    SingleViewGeometryEstimate,
)
from mobile_manipulator.grasping.observed_pipeline import (
    EvaluatedCandidate,
    ObservedCandidatePipelineResult,
    _make_grasp_from_angles,
    generate_and_plan_observed_candidates,
)
from mobile_manipulator.perception.geometry_fit import (
    _G3,
    _PALM_SAMPLE_GRID_LOCAL,
    _algebraic_circle_fit,
    _angular_arc_span_deg,
    _clean_workspace_points,
    _clip_polygon_halfspace,
    _fit_cuboid_single_view,
    _fit_cylinder_single_view,
    _min_area_rect_2d,
    _palm_clearance_and_visibility,
    _ransac_line_2d,
    _refine_circle_gn,
    classify_points_single_frame_visibility,
    cluster_observed_obstacles,
    compute_local_effective_grasp_width,
    extract_m2b1_instance_masks,
    fit_single_view_geometry,
)
from mobile_manipulator.scene.usd_collision_validator import (
    _fast_box_separation,
    build_observed_box_shape,
)
