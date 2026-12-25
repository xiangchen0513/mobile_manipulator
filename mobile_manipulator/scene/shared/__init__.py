"""两类正式研究场景共享基础层：工作区几何、内置资产、建图工作区与运行时场景装配。"""
from mobile_manipulator.scene.shared.assets import (
    AssetPackName,
    BUILTIN_OBJECT_SPECS,
    SHOULDERED_BOTTLE_USD,
    VALID_ASSET_PACKS,
    resolve_asset_pack,
)
from mobile_manipulator.scene.shared.builder import (
    EmptyScene,
    WorkcellScene,
    build_scene_for_runtime,
    reset_scene_for_runtime,
)
from mobile_manipulator.scene.shared.workcell import (
    StaticPartSpec,
    WorkcellGeometry,
)
from mobile_manipulator.scene.shared.workspace import (
    C06_LEGACY_MAPPING_WORKSPACE,
    MappingWorkspaceSpec,
    derive_mapping_workspace_from_scene,
)

__all__ = [
    'AssetPackName',
    'BUILTIN_OBJECT_SPECS',
    'C06_LEGACY_MAPPING_WORKSPACE',
    'EmptyScene',
    'MappingWorkspaceSpec',
    'SHOULDERED_BOTTLE_USD',
    'StaticPartSpec',
    'VALID_ASSET_PACKS',
    'WorkcellGeometry',
    'WorkcellScene',
    'build_scene_for_runtime',
    'derive_mapping_workspace_from_scene',
    'reset_scene_for_runtime',
    'resolve_asset_pack',
]
