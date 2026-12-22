"""Cross-validate archived trial identities and compute denominators."""
from collections import Counter
from pathlib import Path
import csv,sys
from hybrid import old,read
from online import dump,sha

def main(out):
    def table(name):
        return list(csv.DictReader((out/(name+'.csv')).open(encoding='utf-8-sig')))
    for f in ('protocol','phys','frozen','live','ext'):
        for line in (out/(f+'.sha256')).read_text().splitlines():
            h,name=line.split(maxsplit=1)
            assert h==sha(Path(name)),name
    for f in ['inputs','hold_inputs','weights']:
        for name,h in read(out/(f+'.json')).items():
            assert h==sha(Path(name)),name
    for a in ['F0','F1']:
        p=out/'pair' if (out/'pair').exists() else out
        assert sha(out/(a+'.usda'))==sha(p/(a+'.usda'))
        info=read(p/(a+'_probe.json'))
        assert info['body'] and not any(r[-1] for r in info['hole']) and bool(info['rod'])==(a=='F1')
    sec=read(out/'sections.json')
    prior=list(csv.DictReader((old/'choices_with_physics.csv').open(encoding='utf-8-sig')))
    assert len(prior)==80 and {x['selected'] for x in prior if x['selected']}=={u for u,a in sec.items() if a['selected'] and 'old' in a}
    results={r['trial_id']:r for r in table('verdicts')}
    assert len(results)==len(table('verdicts'))==4
    trials={r['trial_id']:r for r in read(out/'bundle.json')['trials']}
    assert results.keys()==trials.keys()
    for k,r in results.items():
        assert r['candidate_id']==trials[k]['candidate_id']
        assert read(out/'safety.json')[trials[k]['uid']]['safe']
    tally=[]
    for name,ids in [('5F',['B5_C02','B5_C06']),('5B_K16',['B5_F0']),('5B_probe',['B5_F1'])]:
        tally.append(dict(group=name,ids=ids,executed=len(ids),extract=sum(results[k]['success']=='True' for k in ids),
                          strict=sum(results[k]['strict']=='True' for k in ids)))
    mainrows=[]
    for r in table('choices'):
        if r['order']=='CS' and r['K']=='16':
            tid=next((k for k,a in trials.items() if a['uid']==r['uid']),None)
            mainrows.append(dict(**r,execution=tid or ('not_tested' if r['uid'] else 'no_plan'),
                extract=results[tid]['success'] if tid else None,strict=results[tid]['strict'] if tid else None))
    assert len(mainrows)==20
    from audit import csv_out
    csv_out(out/'acceptance.csv',mainrows)
    summary=dict(protocol=sha(out/'protocol.json'),old_groups=len(prior),
        mesh=dict(Counter(str(r['old'])+'_'+r['state'] for r in sec.values() if 'old'in r)),
        K16=[r for r in table('budget') if r['K']=='16'],physics=tally,
        holdout={o:sum(bool(r['uid']) for r in table('hold_budget') if r['order']==o and r['K']=='16') for o in ['C','S','CS','SC']},
        dual=dict(screen=len(table('dual')),full=len(read(out/'cu.json')),valid=sum(x['valid'] for x in read(out/'cu.json').values())))
    dump(out/'summary.json',summary)
    print(summary)
if __name__=='__main__':
    main(Path(sys.argv[1]))
