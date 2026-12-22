"""Sanity checks for zero-hit cuRobo and byte differences across Python environments."""
from pathlib import Path
import sys,hashlib
import numpy as np
from hybrid import old,read,guard
from online import dump,env_for,observation
from dual import scene,GraspPose6D

def control(out):
    from mobile_manipulator.planning.curobo_grasp_planner import CuRoboGraspPlanner
    p=CuRoboGraspPlanner(limit_mode='comfort',collision_sphere_buffer=.002)
    rows={}
    for key in ['C01','C02','C06','C08']:
        b=read(out/f'clean/{key}_2v_CS.json')
        r=next(q for x in b['bank'].values() for q in x['rows'] if q['uid']==b['winner'])
        c,kw=scene(b['case'],b['view'])
        g=GraspPose6D(**r['g'])
        p.load_scene_from_validator(kw['validator'],c.base_pose_w,{},online_target_spec=kw['target_object_spec'],
                                        online_target_world_pose=kw['target_world_pose'])
        p._set_finger_gap(g.resolved_pregrasp_opening_m())
        p._set_attached_object(None)
        R=g.rotation_matrix(r['flip'])
        pos=g.eef_position_w()
        p._set_target_proxy_enabled(False)
        qs=p.solve_ik_branches(pos,R,c.base_pose_w)
        p._set_target_proxy_enabled(True)
        pre=p.solve_ik_branches(pos-np.array(g.approach_dir_w)*g.pregrasp_backoff_m,R,c.base_pose_w)
        rows[r['uid']]=dict(flip=r['flip'],target=qs,pre=pre)
        print(key,len(qs),len(pre),flush=True)
    dump(out/'cu_controls.json',rows)
    p.destroy()

def clouds(out):
    sys.addaudithook(guard)
    edge='env_edgegrasp' in sys.executable
    results={}
    for file in sorted((out/'live').glob('C*CS.json')):
        b=read(file)
        path=out/'clean'/file.name
        c,e=env_for(old/'observed'/b['case'],b['view'])
        pts=observation(e).target_points_w
        assert hashlib.sha256(pts.tobytes()).hexdigest()==(b if edge else read(path))['cloud']
        if edge:
            ref=np.load(out/'clouds.npz')[file.stem]
            results[file.stem]=dict(max_m=float(np.abs(ref-pts).max()),identical_float32=np.array_equal(ref.astype('f'),pts.astype('f')))
        else:
            results[file.stem]=pts
    if edge:
        dump(out/'clouds.json',results)
    else:
        np.savez_compressed(out/'clouds.npz',**results)
if __name__=='__main__':
    globals()[sys.argv[1]](Path(sys.argv[2]))
