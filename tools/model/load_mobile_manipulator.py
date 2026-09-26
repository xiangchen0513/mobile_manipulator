"""Minimal Isaac Lab 2.1.1 scene. No controller or RL environment."""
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

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--v02-sim', action='store_true', help='Load the accepted v0.2-alpha simulation asset (collisionfix pipeline)')
parser.add_argument('--steps', type=int, default=0, help='0: run until GUI closes')
parser.add_argument('--screenshot', action='store_true', help='Capture initial GUI viewport into generated/')
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device='cpu', rendering_mode='performance')
args = parser.parse_args()
usd = MOBILE_MANIPULATOR_ROOT / ('assets/mobile_manipulator_v02_collisionfix.usd' if args.v02_sim else 'assets/mobile_manipulator.usd')
if not usd.is_file():
    raise SystemExit(f'Generate USD first: {usd}')
launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720,
                       multi_gpu=False)
app = launcher.app

import isaaclab.sim as sim_utils
from isaacsim.core.api.objects import GroundPlane
from pxr import UsdGeom

try:
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 60, device=args.device))
    # Local Lab 2.1.1 STOP callback renders until PLAY, including during close.
    # This viewer has no physics views to preserve; its main loop handles pause.
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe()
        sim._app_control_on_stop_handle = None
    sim.set_camera_view([2.0, 2.0, 1.6], [0.0, 0.0, 0.45])
    # Locally generated ground avoids fetching the default Nucleus ground asset.
    GroundPlane('/World/Ground', size=10.0, z_position=0.0)
    light = sim_utils.DistantLightCfg(intensity=3000.0)
    light.func('/World/Light', light)
    robot = sim_utils.UsdFileCfg(usd_path=str(usd))
    robot.func('/World/Robot', robot, translation=(0.0, 0.0, 0.03))
    bounds = UsdGeom.BBoxCache(0, ['default', 'render']).ComputeWorldBound(
        sim.stage.GetPrimAtPath('/World/Robot')).ComputeAlignedRange()
    print(f'ROBOT_INITIAL_BOUNDS: {bounds}', flush=True)
    sim.reset()
    print('LAB_LOAD_PASS: reset complete, robot + ground loaded', flush=True)
    if args.screenshot:
        import asyncio
        from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
        for _ in range(30):
            sim.render()
        viewport = get_active_viewport()
        assert viewport is not None, 'Screenshot requires GUI viewport'
        capture = capture_viewport_to_file(viewport, str(MOBILE_MANIPULATOR_ROOT / 'generated/initial_view.png'))
        task = asyncio.ensure_future(capture.wait_for_result(completion_frames=30))
        for _ in range(300):
            app.update()
            if task.done():
                break
        assert task.done() and task.result(), 'Viewport capture did not complete'
        print('SCREENSHOT_PASS', flush=True)
    count = 0
    while app.is_running() and (args.steps == 0 or count < args.steps):
        if sim.is_playing():
            sim.step()
            count += 1
        else:
            app.update()
    print(f'LAB_STEPS_COMPLETE: {count}', flush=True)
except KeyboardInterrupt:
    print('Keyboard interrupt: closing simulator', flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
    print('LAB_LOAD_FAILED', flush=True)
    raise
finally:
    print('LAB_CLOSING', flush=True)
    if sim_utils.SimulationContext.instance() is not None:
        sim_utils.SimulationContext.instance().clear_all_callbacks()
        sim_utils.SimulationContext.clear_instance()
    app.close(wait_for_replicator=False)
    print('LAB_CLOSED', flush=True)
