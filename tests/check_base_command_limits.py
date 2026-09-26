"""Software-only clamp/config checks; never sends high-speed commands to PhysX."""
# Standalone execution: locate this component, independent of cwd/directory depth.
import sys
from pathlib import Path

if __package__ in (None, ""):
    MOBILE_MANIPULATOR_ROOT = next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "mobile_manipulator/project_paths.py").is_file()
    )
    sys.path.insert(0, str(MOBILE_MANIPULATOR_ROOT))
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

from dataclasses import asdict
import math
from types import SimpleNamespace
import torch
from mobile_manipulator.config import BASE_COMMAND_LIMITS, BaseCommandLimits, CONFIGURATION_SOURCE


def check_command_limits():
    from mobile_manipulator.control import PlanarBaseController
    vx, vy, wz = BASE_COMMAND_LIMITS.axis_maxima
    for invalid in (0., -1., float('nan'), float('inf')):
        try:
            BaseCommandLimits(vx_max=invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid bound accepted')
    # Nonzero nonplanar velocity + 90deg pose exercise preservation and transform.
    velocity = torch.tensor([[.1,.2,.3,.4,.5,.6],[-.1,-.2,-.3,-.4,-.5,-.6]])
    original_velocity = velocity.clone()
    quaternion = torch.tensor([[math.sqrt(.5),0.,0.,math.sqrt(.5)]]).repeat(2,1)
    robot = SimpleNamespace(data=SimpleNamespace(root_vel_w=velocity, root_quat_w=quaternion))
    controller = PlanarBaseController(robot, cfg=BASE_COMMAND_LIMITS)
    commands = [[3.,-3.,3.],[-3.,3.,-3.]]
    expected = torch.tensor([[min(3.,vx),-min(3.,vy),min(3.,wz)],
                             [-min(3.,vx),min(3.,vy),-min(3.,wz)]])
    clamped,written = controller.compute(commands)
    assert torch.allclose(clamped,expected)
    assert torch.equal(written[:,2:5],velocity[:,2:5])
    assert torch.allclose(written[:,[0,1,5]],torch.stack((-expected[:,1],expected[:,0],expected[:,2]),dim=1),atol=1e-6)
    assert torch.equal(robot.data.root_vel_w, original_velocity)  # compute must not mutate state
    # Corner retained exactly: this explicitly rejects a vector-norm limiter.
    corner,_ = controller.compute([vx,vy,0.])
    assert torch.equal(corner,torch.tensor([[vx,vy,0.]]).repeat(2,1))
    override = BaseCommandLimits(vx_max=.3,vy_max=.4,wz_max=.6)
    limited,_ = PlanarBaseController(robot,cfg=override).compute(commands)
    assert torch.allclose(limited,torch.tensor([[.3,-.4,.6],[-.3,.4,-.6]]))
    default,_ = PlanarBaseController(robot).compute(commands)
    assert torch.equal(default,clamped)
    return dict(pass_test=True, physical_write=False, configuration_source=CONFIGURATION_SOURCE,
                command_limits=asdict(BASE_COMMAND_LIMITS),
                default_config=dict(commands=commands,clamped_body_targets=clamped.tolist(),pass_test=True),
                override_config=dict(command_limits=asdict(override),commands=commands,
                                     clamped_body_targets=limited.tolist(),pass_test=True),
                per_axis_not_norm=True,nonplanar_preserved=True,transform_unchanged=True)


if __name__ == '__main__':
    import json
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, device='cpu', rendering_mode='performance', multi_gpu=False).app
    try:
        result = check_command_limits()
        (MOBILE_MANIPULATOR_ROOT/'generated/beta2_shared_limits/unit_checks.json').write_text(json.dumps(result,indent=2)+'\n')
        print('COMMAND_LIMIT_UNIT_PASS', json.dumps(result), flush=True)
    finally:
        app.close(wait_for_replicator=False)
