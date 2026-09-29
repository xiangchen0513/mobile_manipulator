"""Free-space surrogate engineering gates, not real G2 or grasp accuracy."""
import numpy as np
from scipy.spatial.transform import Rotation

RESIDUAL_RAD = 0.02
PLANE_ANGLE_DEG = 2.0
POSITION_RANGE_RAD = 1e-3
SETTLING_S = 4.0
REPEATABILITY_RAD = 1e-3  # Same numerical stability envelope as stationary hold.


def finger_geometry(body_poses, pad_centroids):
    rot = [Rotation.from_quat(body_poses[:,i][:,[4,5,6,3]]) for i in range(3)]
    left = rot[1].apply([0.,-1.,0.]); right = rot[2].apply([0.,1.,0.])
    angle = np.rad2deg(np.arccos(np.clip(-np.sum(left*right,axis=1),-1,1)))
    l = rot[1].apply(pad_centroids[0])+body_poses[:,1,:3]
    r = rot[2].apply(pad_centroids[1])+body_poses[:,2,:3]
    separation = np.abs(rot[0].inv().apply(r-l)[:,1])
    return angle, separation


def characterize(q, target, poses, limits, dt, pad_centroids):
    q=np.asarray(q,dtype=float)
    residual=q[:,1:]-q[:,:1]  # Audited gearing=-1, offset=0 for all five followers.
    fd=np.vstack([np.zeros((1,6)),np.diff(q,axis=0)/dt])
    angle,gap=finger_geometry(np.asarray(poses),pad_centroids)
    last=max(1,round(1/dt));window=max(1,round(.5/dt))
    valid=np.zeros(len(q),bool)
    for i in range(window-1,len(q)):
        valid[i]=(np.ptp(q[i-window+1:i+1],axis=0).max()<=POSITION_RANGE_RAD
                  and abs(fd[i]).max()<=.01 and abs(residual[i]).max()<=RESIDUAL_RAD
                  and abs(q[i,0]-target)<=RESIDUAL_RAD and angle[i]<=PLANE_ANGLE_DEG)
    sustained=np.logical_and.accumulate(valid[::-1])[::-1]
    ix=np.flatnonzero(sustained);settling=(int(ix[0])+1)*dt if len(ix) else None
    limit_excess=float(np.maximum(limits[:,0]-q,q-limits[:,1]).max())
    gates=dict(finite=bool(np.isfinite(q).all() and np.isfinite(poses).all()),
        joint_limits=limit_excess<=1e-6, # Float32 endpoint tolerance only.
        mimic=float(abs(residual[-last:]).max())<=RESIDUAL_RAD,
        parallelism=float(angle[-last:].mean())<=PLANE_ANGLE_DEG,
        stability=float(np.ptp(q[-last:],axis=0).max())<=POSITION_RANGE_RAD,
        settling=settling is not None and settling<=SETTLING_S,
        driver_tracking=float(abs(q[-last:,0]-target).max())<=RESIDUAL_RAD)
    return dict(pass_test=all(gates.values()),gates=gates,settling_s=settling,
        max_mimic_residual_rad=float(abs(residual[-last:]).max()),
        mean_mimic_residual_rad=residual[-last:].mean(0).tolist(),
        rms_mimic_residual_rad=np.sqrt((residual[-last:]**2).mean(0)).tolist(),
        plane_angle_mean_deg=float(angle[-last:].mean()),plane_angle_max_deg=float(angle[-last:].max()),
        position_range_rad=float(np.ptp(q[-last:],axis=0).max()),limit_excess_rad=limit_excess,
        final_mean_q=q[-last:].mean(0).tolist(),opening_m=float(gap[-last:].mean()),
        driver_target_rad=target,driver_max_steady_error_rad=float(abs(q[-last:,0]-target).max()),
        max_fd_velocity_rad_s=float(abs(fd).max()))
