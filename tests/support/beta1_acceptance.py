"""Beta1 platform acceptance v2: position-based settlement, frozen home reference.

Thresholds are nominal simulation regression envelopes, NOT xArm/task accuracy.
No automatic baseline fitting during an acceptance run. See the redesign report.
"""
import hashlib
import numpy as np

SCHEMA_VERSION = 2
REFERENCE_SOURCE = 'generated/beta1_acceptance_redesign/repeatability.json'
WINDOW_S = .5
TAIL_S = 1.
REFERENCE_CONFIRMATION_S = 1.1916666666666667
# Worst final-1s statistic across three fresh, unchanged beta1 hold runs.
# Order is xarm_joint1..6. These are measured reference metrics, not a home pose.
REFERENCE = {
    'mean': (8.128521856197641e-7, .00079566782171076, .0011768445434156528,
             .0003105160541647722, .0017769238180365445, 3.5912414227635406e-6),
    'max': (1.341104507446289e-6, .0007973909378051758, .0011775195598602295,
            .00031272508203983307, .001780390739440918, 4.630535840988159e-6),
    'rms': (8.304991310455705e-7, .0007956680144837389, .0011768445727785223,
            .00031051678010467036, .0017769242669237423, 3.6044805294773636e-6),
    'range': (9.08970832824707e-7, 2.9802322387695312e-6, 1.4156103134155273e-6,
              3.4337863326072693e-6, 6.198883056640625e-6, 1.7918646335601807e-6),
    'fd_max': (8.046627044677734e-5, .00021457672119140625, .0001220405101776123,
               .0002808496356010437, .0005578994750976562, .00013589859008789062),
}
REFERENCE_CONTEXT = {
    'mobile_manipulator/config/arm_control_cfg.py': '950638a0ddc76aaae9d6f8a3bc594754cf196bf5dbb18d43fac92e5eb5446000',
    'mobile_manipulator/assets/mobile_manipulator_cfg.py': '421794017984b053820e14c36876ec196fba36e3cffdfb293b0bee92476ef7dd',
    'assets/mobile_manipulator_v02_collisionfix.usd': '745e6347fdcd80dbacbb532b60b6c45cff6572707317f1f89cc161e02fd719c0',
}
# Reviewed Beta3 asset revision: semantic diff contains ONLY five mimic
# naturalFrequency/dampingRatio pairs (400/1). Historical reference and every
# numerical gate remain unchanged. Unknown asset changes still fail closed.
REVIEWED_ASSET_REVISIONS = {
    'bb87570ca76de3d5a05ee72b87e03789042ca63566164e9ef89be7af52b86564':
        'Beta3 G1 surrogate mimic 400/1; generated/beta3_finalization/formal_mimic_postprocess.json',
}


def verify_reference_context(root, dt):
    checks = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() == sha
              for name, sha in REFERENCE_CONTEXT.items()}
    checks['dt'] = bool(np.isclose(dt, 1/120, rtol=0, atol=1e-12))
    original_checks = checks.copy()
    asset = 'assets/mobile_manipulator_v02_collisionfix.usd'
    actual_asset_sha256 = hashlib.sha256((root/asset).read_bytes()).hexdigest()
    reviewed_revision = REVIEWED_ASSET_REVISIONS.get(actual_asset_sha256)
    if reviewed_revision:
        checks[asset] = True
    if not all(checks.values()):
        raise ValueError(f'Beta1 frozen home reference context changed; reviewed re-baselining required: {checks}')
    return dict(passed=True, checks=checks, original_reference_checks=original_checks,
                source=REFERENCE_SOURCE, sha256=REFERENCE_CONTEXT,
                actual_asset_sha256=actual_asset_sha256, reviewed_asset_revision=reviewed_revision,
                numerical_reference_and_thresholds_unchanged=True)


def home_limits():
    limits = {k: 2*np.asarray(REFERENCE[k])+np.deg2rad(.1 if k == 'max' else .05)
              for k in ('mean', 'max', 'rms')}
    limits['range'] = np.maximum(3*np.asarray(REFERENCE['range']), np.deg2rad(.05))
    limits['fd_max'] = np.maximum(3*np.asarray(REFERENCE['fd_max']), np.deg2rad(.1))
    return limits


def position_statistics(q, target, dt):
    q = np.asarray(q, dtype=np.float64)
    e = np.abs(q-np.asarray(target, dtype=np.float64))
    fd = np.diff(q, axis=0)/dt
    return dict(mean=e.mean(0).tolist(), max=e.max(0).tolist(),
                rms=np.sqrt((e*e).mean(0)).tolist(), range=np.ptp(q, axis=0).tolist(),
                fd_mean=fd.mean(0).tolist(), fd_rms=np.sqrt((fd*fd).mean(0)).tolist(),
                fd_max=np.abs(fd).max(0).tolist())


def detect_settling(q, target, dt, error_band, range_limit, fd_limit, deadline_s):
    """Earliest completed window for which every remaining window also passes.

    Report interval start and confirmation separately; no future-motion guarantee.
    Velocity is unfiltered position finite difference, never raw PhysX qd.
    """
    q = np.asarray(q, dtype=np.float64)
    width = round(WINDOW_S/dt)
    if width < 1 or len(q) <= width or not np.isfinite(q).all():
        return dict(passed=False, start_s=None, confirmed_s=None, reason='insufficient or nonfinite position data')
    errors = np.abs(q-target)
    fd = np.abs(np.diff(q, axis=0)/dt)
    valid = np.array([((errors[end-width:end+1] <= error_band).all(axis=0)
                       & (np.ptp(q[end-width:end+1], axis=0) <= range_limit)
                       & (fd[end-width:end] <= fd_limit).all(axis=0))
                      for end in range(width, len(q))])
    def confirmation(ok):
        outside = np.flatnonzero(~ok)
        idx = int(outside[-1]+1) if len(outside) else 0
        return (idx+width)*dt if idx < len(ok) else None
    confirmed = confirmation(valid.all(axis=1))
    return dict(passed=confirmed is not None and confirmed <= deadline_s+1e-12,
                start_s=confirmed-WINDOW_S if confirmed is not None else None,
                confirmed_s=confirmed, per_joint_confirmed_s=[confirmation(v) for v in valid.T],
                window_s=WINDOW_S, deadline_s=deadline_s,
                passing_window_count=int(valid.all(axis=1).sum()),
                definition='Earliest completed 0.5s window satisfying error/range/position-FD bounds for all six joints, with all later windows passing through phase end.',
                error_band_rad=np.broadcast_to(error_band, (6,)).tolist(),
                position_range_limit_rad=np.broadcast_to(range_limit, (6,)).tolist(),
                position_fd_max_limit_rad_s=np.broadcast_to(fd_limit, (6,)).tolist())


def evaluate_position_response(q, target, dt, home=False):
    q = np.asarray(q, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 6 or target.shape != (6,) or not np.isfinite(target).all():
        raise ValueError('Expected finite six-axis target and Nx6 position history')
    if len(q) < round(TAIL_S/dt)+1 or not np.isfinite(q).all():
        return dict(passed=False, reason='insufficient or nonfinite position history')
    duration = (len(q)-1)*dt
    limits = home_limits() if home else dict(mean=np.full(6,.04), max=np.full(6,.05),
                                            range=np.full(6,.04), fd_max=np.full(6,.04))
    deadline = (np.ceil(max(1.,2*REFERENCE_CONFIRMATION_S)*2)/2 if home else duration-TAIL_S)
    settling = detect_settling(q,target,dt,limits['max'],limits['range'],limits['fd_max'],
                               min(float(deadline),duration-TAIL_S))
    tail = q[-(round(TAIL_S/dt)+1):]
    stats = position_statistics(tail,target,dt)
    checks = {k: bool((np.asarray(stats[k]) <= v).all()) for k,v in limits.items()}
    peak = np.abs(q-target)
    return dict(passed=settling['passed'] and all(checks.values()), kind='home_regression' if home else 'dynamic_tracking',
                settling=settling, last_1s=stats, last_1s_checks=checks,
                limits={k:v.tolist() for k,v in limits.items()},
                peak_error_rad=peak.max(0).tolist(), peak_time_s=(peak.argmax(0)*dt).tolist(),
                peak_role='reported; no universal startup max-error precision gate',
                threshold_class='nominal simulation regression / engineering gate; not real or task accuracy',
                raw_physx_joint_vel_used_for_settling=False)


def self_test():
    """Adversarial position histories guard the new gate semantics without Isaac."""
    dt=1/120; target=np.zeros(6); q=np.zeros((601,6))
    assert evaluate_position_response(q,target,dt,home=True)['passed']
    # Safe convergence is not rejected merely for an early large error.
    transient=q.copy();transient[:30,2]=np.linspace(.06,0,30)
    assert evaluate_position_response(transient,target,dt,home=True)['passed']
    biased=q.copy();biased[:,2]=.02
    assert not evaluate_position_response(biased,target,dt,home=True)['passed']
    oscillating=q.copy();oscillating[:,2]=.001*np.sin(np.arange(601)*.5)
    assert not evaluate_position_response(oscillating,target,dt,home=True)['passed']
    drift=q.copy();drift[:,2]=np.arange(601)*dt*.002
    assert not evaluate_position_response(drift,target,dt,home=True)['passed']
    late=q.copy();late[550:,2]=.02
    assert not evaluate_position_response(late,target,dt,home=True)['passed']
    delayed=q.copy();delayed[:420,2]=.02
    assert not evaluate_position_response(delayed,target,dt,home=True)['passed']
    assert not evaluate_position_response(q[:30],target,dt,home=True)['passed']
    nonfinite=q.copy();nonfinite[100,2]=np.nan
    assert not evaluate_position_response(nonfinite,target,dt,home=True)['passed']
    assert not evaluate_position_response(q+.06,target,dt)['passed']
    # No qd argument exists: a numerical raw-velocity bias cannot affect these gates.
    print('BETA1_ACCEPTANCE_SELF_TEST_PASS: convergence, offset, oscillation, drift, late excursion, deadline, insufficient data, NaN, dynamic failure')


if __name__ == '__main__':
    self_test()
