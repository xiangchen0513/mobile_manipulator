import sys,torch
from pathlib import Path
from freeze import read,GraspPose6D
from mobile_manipulator.planning.curobo_batch_ik import BatchIK,Query
out=Path(sys.argv[1])
s=BatchIK(8,out,multi_env=True)
a=read(out/'set.json')['main'][1]
q=Query.grasp('box',a['base'],GraspPose6D(**a['g']),a['ref_flip'],False,read(out/'world.json')[a['scene']][:-1])
from dataclasses import replace
import numpy as np
r=replace(q,uid='block',boxes=q.boxes+[dict(p=q.position,R=np.eye(3),size=[.15]*3)])
for batch in [[q,r,q],[r,q,r],[q]*8,[r]*8]:
 print([x['values'][:,6].sum() for x in s.solve(batch)],s.stats[-1],flush=True)
print(s.ik.kinematics.config.kinematics_config.link_spheres.shape)
s.close()
