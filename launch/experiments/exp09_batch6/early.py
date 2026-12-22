"""Paired diagnostic only. Do not replace the frozen all-optimizer runs."""
from ik6 import *
def run(out,cap):
    d=np.load(out/'bench1.npz')
    base=[.28,0.,0.]
    key='C02_shelf_simple_box:2v'
    boxes=read(out/'world.json')[key][:-1]
    b=[Query(str(i),base,*fk.tcp_world_pose(base,q,0.),.078,boxes) for i,q in enumerate(d['joints'])]
    s=BatchIK(cap,out,multi_env=cap>1,per_slot=cap>1)
    try:
        s.ik.config.exit_early=True
        s.solve(b[:1])
        for name,qs in [('bench',b),('real',requests(out))]:
            res=s.solve(qs)
            vals=np.stack([r.pop('values') for r in res])
            src=out/f'early{cap}_{name}'
            np.savez_compressed(str(src)+'.npz',values=vals,seeds=s.default)
            dump(src.with_suffix('.json'),dict(rows=res,stats=s.stats[-1]))
            print(name,sum(vals[:,:,6].any(1)),s.stats[-1]['wall_ms'],flush=True)
    finally:
        s.close()
if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]))
