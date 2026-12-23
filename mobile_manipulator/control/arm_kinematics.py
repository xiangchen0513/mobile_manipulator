"""共享已验证的 URDF arm-base FK/Jacobian；主实现已迁至 kinematics/chain.py，保留本路径兼容导出。"""
from mobile_manipulator.kinematics.chain import UrdfArmChain, _rpy

__all__ = ['UrdfArmChain']
