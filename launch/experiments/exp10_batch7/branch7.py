"""One-to-one comparison of post-audit branch representatives. Also test C/D on known FK positives."""
from bench7 import *
from scipy.optimize import linear_sum_assignment
def main(out):
    key='C02_shelf_simple_box:2v'
    base=[.28,0.,0.]
    world=read(out/'static.json')[key]
    positives=read(out/'positive_prior.json')
    poses=[fk.tcp_world_pose(base,q,0) for q in positives.values()]
    p,R=map(np.stack,zip(*poses))
    b=reach(p,R[:,:,2],np.tile(base,(len(p),1)))
    _,s,pairs=next(local(p,R,np.zeros(len(p)),np.full(len(p),.078),np.full(len(p),.078),world))
    print(len(b),'max_excess min_gap',b.max(),s.min())
    csv_out(out/'fk_checked.csv',[dict(uid=k,excess=x,static_mm=y,pair=z) for k,x,y,z in zip(positives,b,s,pairs)])
    def load(m,n):
        a=defaultdict(list)
        for x in read(out/f'positive_{m}{n}.json')['reps']:
            if x['obb']:a[x['uid']].append(np.array(x['q']))
        return a
    ref=load('full',32)
    losses=[];summ=[]
    for method in ['full','kin','cpu']:
        for n in [1,4,8,32]:
            dest=load(method,n)
            delta=[]
            for uid,u in ref.items():
                v=dest.get(uid,[])
                cost=np.max(np.abs(np.array(u)[:,None,:]-np.array(v).reshape(1,-1,6)),axis=2)
                rows,cols=linear_sum_assignment((cost>=.15)*100+cost)
                ok={i for i,j in zip(rows,cols) if cost[i,j]<.15}
                for i,q in enumerate(u):
                    if i in ok:continue
                    delta.append(dict(method=method,n=n,uid=uid,q=q.tolist(),alternatives=len(v),ref_count=len(u)))
            losses.extend(delta)
            summ.append(dict(method=method,n=n,lost=len(delta),empty=sum(not dest.get(k) for k in ref),
                    one_missing=sum(len(v)==1 and not dest.get(k) for k,v in ref.items()),
                    other_solution=sum(bool(x['alternatives']) for x in delta)))
    csv_out(out/'branch_losses.csv',losses)
    csv_out(out/'branch_summary.csv',summ)
    flags=read(out/'flags.json')
    a={(x['tag'],x['flip']):x for x in flags if x['source']=='B6'}
    def check(uid):
        tag,f,k=uid.split('/')
        r=a[tag,int(f)]
        return not r['C'] and not r['D']
    import csv
    for x in csv.DictReader((out/'prior.csv').open(encoding='utf-8-sig')):
        if x['obb']=='True':assert check(x['uid'])
    for f in (out/'runs').glob('hard*/*.json'):
        assert all(check(k) for k in read(f)['good'])
    for k in ['B4','B5','B6','K4']:
        rec=[x for x in flags if x['source']==k]
        for mask in ['C','D','CD']:
            def passed(x,end):
                return ('C' not in mask or x['excess_'+end]<=8) and ('D' not in mask or x[end+'_mm']>=-10)
            print(k,mask,'G/P/both',*[sum(all(passed(r,q) for q in stage) for r in rec)for stage in ('G','P','GP')])
if __name__=='__main__':main(Path(sys.argv[1]))
