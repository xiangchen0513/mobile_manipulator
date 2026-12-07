"""项目启动层：独立选择 RTX 设备，保留原始 Kit 参数，不接触物理调参。"""
import json
import os

from .simulation_cfg import validate_device


def prepare_launch(args):
    """在 AppLauncher 前调用；返回请求记录，原地补充 args.kit_args。

    Kit 使用 Lab 2.1.1 的 str.split 解析规则。冲突显式报错，不能按顺序
    偷偷覆盖用户值。未指定 render_gpu 时保留 Kit/AppLauncher 原选择。
    """
    validate_device(args.device)
    render_gpu = getattr(args, 'render_gpu', None)
    if render_gpu is not None and (type(render_gpu) is not int or render_gpu < 0):
        raise ValueError('--render-gpu must be a nonnegative integer')
    raw = getattr(args, 'kit_args', '') or ''
    tokens = raw.split()
    keys = ('/renderer/activeGpu', '/renderer/multiGpu/enabled')
    values = {}
    for key in keys:
        hits = [t for t in tokens if t == '--'+key or t.startswith('--'+key+'=')]
        if len(hits) > 1:
            raise ValueError(f'duplicate Kit setting: {key}')
        if hits:
            if '=' not in hits[0]:
                raise ValueError(f'Kit setting must use --{key}=VALUE')
            values[key] = hits[0].split('=', 1)[1]
    active = values.get(keys[0])
    if active is not None:
        if not active.isdecimal():
            raise ValueError('Kit activeGpu must be a nonnegative integer')
        if render_gpu is not None and int(active) != render_gpu:
            raise ValueError('--render-gpu conflicts with --kit_args activeGpu')
        render_gpu = int(active)
    additions = []
    if render_gpu is not None and active is None:
        additions.append(f'--/renderer/activeGpu={render_gpu}')
    multi = values.get(keys[1])
    if multi is not None and multi.lower() not in ('true', 'false'):
        raise ValueError('Kit multiGpu/enabled must be true or false')
    if multi is None:
        additions.append('--/renderer/multiGpu/enabled=false')
        multi = 'false'
    args.kit_args = raw + ((' ' if raw else '') + ' '.join(additions) if additions else '')
    result = dict(physics_device=args.device, render_gpu=render_gpu,
                  render_source='explicit Kit setting' if render_gpu is not None else 'AppLauncher default',
                  multi_gpu=multi.lower() == 'true', kit_args=args.kit_args,
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', '<not set>'))
    print('[LAUNCH_REQUEST] '+json.dumps(result), flush=True)
    return result


def report_runtime_devices(request, sim=None):
    """只读实际 Kit settings / SimulationContext；不将请求值冒充实际值。"""
    import carb.settings
    settings = carb.settings.get_settings()
    result = dict(request=request,
                  renderer_active_gpu=settings.get('/renderer/activeGpu'),
                  renderer_multi_gpu=settings.get('/renderer/multiGpu/enabled'),
                  physics_cuda_device_setting=settings.get('/physics/cudaDevice'),
                  simulation_device=str(sim.device) if sim is not None else None)
    print('[LAUNCH_RUNTIME] '+json.dumps(result), flush=True)
    return result
