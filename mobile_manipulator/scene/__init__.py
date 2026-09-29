"""Scene abstractions, independent of robot assets and command controllers."""

__all__ = ['PlanarSupportCfg', 'configure_planar_support', 'audit_planar_support']

# Preset configuration is usable before AppLauncher; defer USD-dependent helpers.
def __getattr__(name):
    if name in __all__:
        from . import planar_support
        return getattr(planar_support, name)
    raise AttributeError(name)
