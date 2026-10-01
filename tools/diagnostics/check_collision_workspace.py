"""C3.5 单实例诊断入口；实际 GUI Demo、collider audit、contact 与任务回归。"""
from pathlib import Path
import sys

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p/'mobile_manipulator/project_paths.py').is_file())


def run_check(demo, app, root, mode):
    from datetime import datetime
    import json
    import numpy as np
    from scipy.spatial.transform import Rotation
    from pxr import Usd, UsdPhysics, PhysxSchema
    from mobile_manipulator.scene.collision_geometry import (
        collect_collision_geometry, pose_matrix, clearance, joint_margins, UrdfBodyPoses)
    from mobile_manipulator.scene.contact_observation import ContactObservation
    from mobile_manipulator.config import ARM_CONTROL_CFG

    out = root/'generated/evidence/table_edge_workspace'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    report = dict(pass_test=False, mode=mode, scene='occlusion40' if demo.scene.cfg.occluder else 'tabletop40',
                  physics_parameters_changed=False, common_action_changed=False, general_self_collision='DEFERRED')
    observer = demo.collision_observer or ContactObservation(demo.sim.stage, demo.wheels.values())
    original_step = demo.step
    shapes = collect_collision_geometry(demo.sim.stage)
    report['colliders'] = shapes
    report['runtime_stats'] = demo.audit['runtime_stats']
    report['reporting_bodies'] = observer.reporting_bodies
    report['self_collision'] = []
    for prim in Usd.PrimRange.Stage(demo.sim.stage):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            report['self_collision'].append(dict(path=str(prim.GetPath()),
                enabled=PhysxSchema.PhysxArticulationAPI(prim).GetEnabledSelfCollisionsAttr().Get()))
    limits = np.asarray(demo.runtime_server.limits)
    fk = UrdfBodyPoses(root/'generated/mobile_manipulator_v02_isaac.urdf')
    candidates = {}

    def snapshot(label):
        body_state = demo.robot.data.body_state_w[0].cpu().numpy().copy()
        bodies = {name:pose_matrix(state[:3],state[3:7]) for name,state in zip(demo.robot.body_names,body_state)}
        joints = demo.robot.data.joint_pos[0].cpu().numpy().copy()
        q = joints[demo.ids]
        return dict(label=label, body_poses={name:matrix.tolist() for name,matrix in bodies.items()},
                    joint_positions=dict(zip(demo.robot.joint_names,map(float,joints))),
                    arm_q_rad=q.tolist(), joint_margins=joint_margins(q,limits,ARM_CONTROL_CFG.joint_names),
                    base_table=clearance(shapes,bodies,groups=('base',)),
                    arm_table=clearance(shapes,bodies,groups=('arm',)),
                    gripper_table=clearance(shapes,bodies,groups=('gripper',)),
                    contacts=observer.snapshot())

    def checked_step():
        result = original_step()
        if not app.is_running() or not demo.sim.is_playing():return result
        if observer.latched:
            demo.keyboard.clear()
            demo.controller.apply([0.,0.,0.])
            demo.arm_command.reset(demo.robot.data.joint_pos[0,demo.ids].cpu().numpy().tolist())
            raise RuntimeError('UNSAFE_CONTACT: stopped at first external contact')
        if demo.arm_command.state == 'HOLD':
            key = tuple(np.round(demo.arm_command.target,6))
            actual = demo.robot.data.joint_pos[0,demo.ids].cpu().numpy()
            if np.max(np.abs(actual-np.asarray(key))) < .012:
                candidates[key] = snapshot('settled_target')
        return result

    try:
        while demo.settle_steps:original_step()
        for _ in range(60):original_step()
        report['home'] = snapshot('home')
        assert not observer.latched,observer.snapshot()
        reference = report['home']
        predicted = fk.evaluate(np.asarray(reference['body_poses']['base_footprint']),reference['joint_positions'])
        errors = {}
        for name,actual in reference['body_poses'].items():
            delta = np.linalg.inv(predicted[name]) @ np.asarray(actual)
            errors[name] = dict(translation_m=float(np.linalg.norm(delta[:3,3])),
                                rotation_deg=float(np.rad2deg(Rotation.from_matrix(delta[:3,:3]).magnitude())))
        report['fk_runtime_validation'] = errors
        assert max(v['translation_m'] for v in errors.values()) < .001, errors
        assert max(v['rotation_deg'] for v in errors.values()) < .1, errors
        report['limits_rad'] = limits.tolist()
        report['legacy_guard_body_bounds'] = {name:[lo.tolist(),hi.tolist()] for name,(lo,hi) in demo.body_local_bounds.items()}
        # 只读 scene query 确认当前 cooked PhysX bodies，并记录 hit 可用字段。
        import carb
        import omni.physx
        from pxr import Gf
        hits = []
        def hit_callback(hit):
            hits.append(dict(body=str(hit.rigid_body),collision=str(getattr(hit,'collision','unknown')),
                             fields=[n for n in dir(hit) if not n.startswith('_')]))
            return True
        omni.physx.get_physx_scene_query_interface().overlap_box(
            Gf.Vec3f(5,5,5),Gf.Vec3f(0,0,1),carb.Float4(0,0,0,1),hit_callback,False)
        report['physx_query_hits'] = hits
        registered={h['collision'] for h in hits}
        for shape in shapes:
            shape['physx_query_registered']=shape['path'] in registered
            assert not shape['enabled'] or shape['physx_query_registered'],shape['path']
        report['urdf_collision_links'] = []
        import xml.etree.ElementTree as ET
        for link in ET.parse(root/'generated/mobile_manipulator_v02_isaac.urdf').getroot().findall('link'):
            report['urdf_collision_links'].append(dict(link=link.get('name'),
                geometry=[list(c.find('geometry'))[0].tag for c in link.findall('collision')]))
        if mode == 'audit':
            from tools.analysis.table_edge_workspace import run_analysis
            (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
            report['workspace'] = run_analysis(report, root, out)
        elif mode in ('mission01','mission02'):
            demo.step = checked_step
            if mode == 'mission01':
                from mobile_manipulator.tasks.ground_truth_grasp import run
                grasp = run(demo,app,root,trials=1)
            else:
                from mobile_manipulator.tasks.ground_truth_grasp_rgbd import run
                camera = run(demo,app,root)
                report['camera_result'] = camera
                observation_key=tuple(np.round(camera['observation_target_q_rad'],6))
                assert observation_key in candidates
                report['observation'] = candidates[observation_key]
                assert camera['pass_test']
                # 使用该函数刚写入的原格式结果，保持唯一 grasp report。
                paths = list((root/'generated/evidence/ground_truth_grasp_rgbd').glob('*/grasp_result.json'))
                latest = max(paths,key=lambda p:p.parent.name)
                report['mission02_evidence'] = str(latest.parent.relative_to(root))
                grasp = json.loads(latest.read_text())
            report['grasp_result'] = grasp
            assert grasp['pass_test'], grasp
            pose_rows = {}
            for stage in grasp['trials'][0]['stages']:
                if 'target_q' not in stage:continue
                key = tuple(np.round(stage['target_q'],6))
                assert key in candidates,(stage['name'],'missing runtime pose')
                pose_rows[stage['name']] = candidates[key]
            report['key_poses'] = pose_rows
            report['final_hold'] = snapshot('hold')
            report['task_contact_classification_pass'] = (
                observer.counts['TASK_FINGER_TARGET'] > 0 and not observer.latched)
            assert report['task_contact_classification_pass']
        elif mode == 'occlusion':
            demo.step = checked_step
            from mobile_manipulator.tasks.occlusion_scene import run
            run(demo,app,root,check=True)
            paths = list((root/'generated/evidence/occlusion_scene').glob('*/report.json'))
            latest = max(paths,key=lambda p:p.parent.name)
            report['occlusion_result'] = json.loads(latest.read_text())
            assert report['occlusion_result']['pass_test']
            report['observation'] = snapshot('observation')
        elif mode == 'contact':
            from tools.diagnostics.table_edge_contact_probe import run_probe
            report['contact_probe'] = run_probe(demo,app,shapes,observer,original_step)
            assert report['contact_probe']['pass_test']
        report['pass_test'] = True
    finally:
        demo.step = original_step
        report['contacts'] = observer.snapshot()
        observer.close()
        from mobile_manipulator.tasks.ground_truth_grasp import _jsonable
        (out/'summary.json').write_text(json.dumps(_jsonable(report),indent=2,allow_nan=False)+'\n')
        print('COLLISION_WORKSPACE_RESULT',report['pass_test'],str(out),flush=True)


if __name__ == '__main__':
    import argparse,runpy
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('audit','mission01','mission02','occlusion','contact'),default='audit')
    options,framework_args=parser.parse_known_args()
    selected=options.mode
    sys.path.insert(0,str(ROOT))
    sys.argv=[str(ROOT/'launch/mobile_manipulator_gui.py'),'--scene',
              'occlusion40' if selected=='occlusion' else 'tabletop40',
              '--collision-workspace-check','--collision-workspace-mode',selected]
    if selected in ('mission02','occlusion'):
        sys.argv.extend(['--enable_cameras','--camera-profile','real_intrinsics','--camera-preview'])
    sys.argv.extend(framework_args)
    runpy.run_path(sys.argv[0],run_name='__main__')
