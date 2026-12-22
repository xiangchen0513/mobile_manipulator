"""第四批交叉核对。成功分母按运行层级分开。"""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np
from online import dump,sha,C,NETS


def main(out):
    def table(name):
        with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))

    hashes=[sha(out/f'{k}.json') for k in ('baseline','stripped','coverage')]
    assert len(set(hashes))==1
    assert all(sha(Path(k))==v for k,v in json.loads((out/'inputs.json').read_text()).items())
    choices=table('choices_with_physics')
    assert len(choices)==80 and len(table('budgets'))==560
    rates={}
    for m in (C,*NETS):
        rates[m]={}
        for v in ('1v','2v'):
            a=[r for r in choices if r['method']==m and r['view']==v]
            assert len(a)==10
            rates[m][v]=dict(n=10,first=sum(bool(r['selected']) for r in a),
                selected_v2=sum(r['selected_v2']=='True' for r in a),any_v2_16=sum(int(r['top16v2'])>0 for r in a),
                full_plan=sum(int(r['full'])>0 for r in a))
    contacts=table('contact')
    active={}
    for b in ['xarm_left_finger','xarm_right_finger']:
        subset=[r for r in contacts if r['body']==b and r['phase']=='hold' and float(r['separation_mm'])<=0]
        xyz=np.array([[float(r[k]) for k in ('u','v','z')] for r in subset])
        active[b]=dict(steps=len({r['step'] for r in subset}),n=len(subset),min_mm=xyz.min(0),max_mm=xyz.max(0))
    approach=[r for r in contacts if r['phase']=='approach']
    mugs=table('mugs')
    assert len(mugs)==len({r['uid'] for r in mugs})==4508
    handle=[r for r in mugs if r['method'] in NETS and r['part']=='外捏把手']
    historic=table('history')
    ok=[r for r in historic if r['success']=='True']
    clean=[r for r in ok if r['unexpected']=='False']
    wide=table('wide')
    assert len(wide)==2201 and len(list((out/'recheck').glob('*.json')))==54
    dump(out/'summary.json',dict(freeze_sha256=hashes[0],planning=rates,states=dict(Counter(r['state'] for r in choices)),
        physical_new=json.loads((out/'physical.json').read_text())['trials'],
        historical_selected=dict(trials=len(historic),unique=len({r['uid'] for r in historic}),passed=len(ok),
                                 passed_no_unexpected=len(clean),passed_no_unexpected_or_early=sum(r['early']=='0' for r in clean)),
        mug_external_pinches=dict(n=len(handle),full_stages=dict(Counter(r['pool'] for r in handle))),
        hold_nonpositive_separation=active,approach_report_steps=len({r['step'] for r in approach}),
        min_approach_separation_mm=min(float(r['separation_mm']) for r in approach),
        synthetic_only=dict(physics=None,top16=[r for r in wide if r['selected']=='True' and r['method']!='manual'],
                            through_full=[r for r in wide if r['stage']=='ok' and r['through']=='True'])))


if __name__=='__main__':
    main(Path(sys.argv[1]))
