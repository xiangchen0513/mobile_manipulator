"""Extra breakdown only. Line timing changes runtime, so never pool with main A/B."""
from bench7 import *
import inspect
def run(out):
    import sys
    solver=BatchIK(8,out,multi_env=True,num_seeds=4,per_slot=True,diagnostic='full')
    cuda=solver.torch.cuda
    lines,start=inspect.getsourcelines(BatchIK.solve)
    def number(s):
        (i,)=[i for i,line in enumerate(lines) if line.strip().startswith(s)]
        return start+i
    marks={number(s):k for s,k in [('if self.per_slot:',0),('for slot in range(self.capacity',1),('p=t.as_tensor',2),
        ('result=self.ik.solve_pose',3),('ids=result.debug_info',4),('vals=t.cat',5),('for k,(ix,r,_,_)',6),('times.append',7)]}
    data=[]
    def tick(frame,event,arg):
        if event=='line' and frame.f_lineno in marks and (not times or times[-1][0]!=marks[frame.f_lineno]):
            cuda.synchronize()
            times.append((marks[frame.f_lineno],clock()))
        return tick
    def watch(frame,event,arg):
        if frame.f_code is BatchIK.solve.__code__:return tick
    fields=['width','scene','upload','opt','verify','pack_download','reorder']
    for src in ('hard','mix'):
        batch,qs,keys=inputs(out,src)
        flags=screen(batch,read(out/'static.json'),'CD_short')
        sub=[q for i,q in enumerate(qs) if not(flags[i//2]['C'] or flags[i//2]['D'])]
        solver.solve(qs[:8])
        for mode,use,ix in [('none',qs,0),('CD',sub,3 if src=='hard' else 1)]:
            times=[]
            sys.settrace(watch)
            try:
                result=solver.solve(use)
            finally:
                sys.settrace(None)
            ref=np.load(out/f'runs/{src}_full_4/{ix}.npz')['values']
            assert np.array_equal(ref[:,:,6],np.stack([x['values'] for x in result])[:,:,6])
            stats=solver.stats[-1]
            assert [k for k,t in times]==list(range(8))*len(stats['chunks']), [x for x,t in times[:28]]
            ms=np.diff(np.array([t for k,t in times]).reshape(-1,8),axis=1)*1000
            for i,(vals,c) in enumerate(zip(ms,stats['chunks'])):
                data.append(dict(pool=src,mode=mode,batch=i,n=c['n'],local_group_ms=stats['group_ms'] if i==0 else 0,**dict(zip(fields,vals))))
            print(src,mode,len(use),stats['group_ms'],ms.sum(0).round(2),flush=True)
            csv_out(out/'profile.csv',data)
    solver.close()
if __name__=='__main__':
    run(Path(sys.argv[1]))
