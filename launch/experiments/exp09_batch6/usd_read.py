"""Read composed joint drive attributes without launching a simulator."""
from pxr import Usd
stage=Usd.Stage.Open('description/parallel_gripper.usda')
for p in stage.Traverse():
    if p.GetName().startswith('xarm_joint'):
        print(p.GetPath(),{a.GetName():a.Get() for a in p.GetAttributes() if 'drive:' in a.GetName() or 'riction' in a.GetName()})
    for a in p.GetAttributes():
        if 'IterationCount' in a.GetName():
            print(p.GetPath(),a.GetName(),a.Get())
import numpy as np,sys
from pxr import UsdGeom
for side in ['left','right']:
    p=stage.GetPrimAtPath('/car_with_xarm/xarm_'+side+'_finger/parallel_shape')
    mat=np.array(UsdGeom.Xformable(p).GetLocalTransformation())
    v=np.array(p.GetAttribute('points').Get())@mat[:3,:3]+mat[3,:3]
    print(side,len(v),v.min(0),v.max(0))
    np.save(sys.argv[1]+'/'+side+'.npy',v)
