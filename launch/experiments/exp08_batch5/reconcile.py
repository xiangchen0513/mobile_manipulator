"""Only the two divergent runs. Restore 3C network obstacle density. Keep 4B local check."""
import sys
from pathlib import Path
from hybrid import run,old,guard
from online import dump,sha
from mobile_manipulator.perception.edgegrasp_adapter import EdgeGraspNetGenerator

if __name__=='__main__':
    sys.addaudithook(guard)
    out=Path(sys.argv[1])
    gen=EdgeGraspNetGenerator(use_vn=False,device='cuda',sample_number=32,max_edges_per_call=1500)
    dump(out/'weights.json',{str(p):sha(p) for p in gen.ckpt_files})
    generate=gen.generate
    class Original:
        def generate(self,obs,**kw):
            from online import env_for
            c,e=env_for(path,v)
            raw=e.build_grasp_observation(obstacle_resolution_m=None,max_obstacle_points=None)
            print(v,len(obs.obstacle_points_w),len(raw.obstacle_points_w),flush=True)
            return generate(raw,**kw)
    path=next((old/'observed').glob('C10*'))
    for v in ('1v','2v'):
        dump(out/f'restored_{v}.json',run(path,v,'CS',gen=Original()))
