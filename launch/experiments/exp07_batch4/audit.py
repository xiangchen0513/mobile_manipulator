"""4A/4B/4C 冻结后逐 ID 连接、离线分层与预算统计。"""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from mobile_manipulator.perception.observation_replay import load_online_observation_case, load_offline_gt_case
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPose6D
from online import B,OBS,GG,VN,STD,C,dump,sha
from parts import parts, frame
from check import evaluate_gt, _self_plan_to_segments


def read(f):
    return json.loads(f.read_text())


def records(f):
    return map(json.loads,f.open())


def csv_out(path,rows):
    with path.open('w',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def history(out):
    cmp=read(B/'task3e/task3e_unified_offline_comparison.json')
    result={r['trial_id']:r for r in read(B/'task3e/task3e_physx_shelf_results.json')['trials']}
    trials=read(B/'task3e/task3e_physx_bundle.json')['trials']
    compare=[]
    old=defaultdict(list)
    for tr in trials:
        tid=tr['trial_id']
        au=next(x for x in cmp['representative_planning_audit'] if x['trial_prefix']==tid.rsplit('_',1)[0])
        px=result[tid]
        backend=tr['planner_name']
        is_self=backend=='self_GraspPlanner6D'
        flip=au['self_flipped_180' if is_self else 'curobo_flipped_180']
        cid=tr['case_id']
        run=next(a for a in read(out/'baseline'/f'{cid[:3]}_2v.json') if a['method']==tr['grasp_source'])
        uid='__'.join([cid,'2v',run['method'],tr['candidate_id']])
        win=next((r for r in run['rows'] if r['uid']==run['selected']),None)
        same=run['selected']==uid
        segments=_self_plan_to_segments(SimpleNamespace(**win['plan']),run['q_start']) if win else None
        ca=px['contact_audit']
        row=dict(trial=tid,uid=uid,pool=tr['selection_pool'],old_rank=tr['s2_rank'],online=run['selected'],
                 same_id=same,old_flip=flip,new_flip=win['flip'] if win else None,
                 same_flip=same and flip==win['flip'],same_backend=is_self,same_segments=segments==tr['segments'],
                 same_grasp=same and all(tr['grasp'][k]==win['g'][k] for k in tr['grasp']),
                 input='same replay 2v by source; historical hashes absent',start='canonical; actual reset state not logged',
                 physics='legacy 120Hz CPU 0.35 rad/s by source; no complete runtime fingerprint',
                 transfer=False,success=px['success'],gap=px['opening_gap_mm'],unexpected=ca['any_unexpected_contact'],
                 early=ca['finger_target_during_approach_steps'],counts=ca['unexpected_counts'],old_part=au['mug_region'])
        compare.append(row)
        old[uid].append(row)
    csv_out(out/'history.csv',compare)
    for group in ['table','shelf']:
        for cid,cases in read(OBS.parent/f'physx_batch1_{group}.json')['physx_results'].items():
            for tag,d in cases.items():
                if not tag.startswith('manual_mug_') or not d['executed']:
                    continue
                uid=cid+'__2v__offline_mug_rim_probe__'+tag[7:]
                old[uid].append(dict(trial='B1_'+cid[:3]+'_'+tag,success=d['success'],gap=d['opening_gap_mm'],
                    early=d['contact_audit']['finger_target_during_approach_steps'],counts=d['contact_audit']['unexpected_counts'],old_flip=None))
    dump(out/'historical_physics.json',old)
    return old,cmp


def main(out):
    assert sha(out/'baseline.json')==sha(out/'stripped.json')==sha(out/'coverage.json')
    old,cmp=history(out)
    eg=read(B/'edgegrasp/task3c_edgegrasp_replay_summary.json')['variants']
    gg=read(B/'graspgenx/task3b_graspgenx_replay_summary.json')['results']
    store={r['candidate_id']:r for r in records(B/'candidate_store/candidates_intrinsic.jsonl')}
    ev=defaultdict(list)
    for r in records(B/'candidate_store/base_pose_evaluations.jsonl'):
        ev[r['candidate_id']].append(r)
    web={}
    for f in (B/'visualizations').glob('C0[68]*html'):
        d=json.JSONDecoder().raw_decode(f.read_text().split('const DATA = ')[1])[0]
        for r in d['candidates']:
            web[r['candidate_id']]=r['primary_status']
            assert not any(e.get('physx_executed') for e in r['evaluations'])
    budgets,summary,joined,labels,v2s=[],[],[],{},{}
    group=defaultdict(Counter)
    for f in sorted((out/'coverage').glob('C*.json')):
        first=read(out/'baseline'/f.name)
        spec=read(f)
        cid=spec[0]['case']
        view=spec[0]['view']
        case=load_online_observation_case(OBS/cid)
        gt=load_offline_gt_case(OBS/cid)
        mug=cid[1:3] in ('05','06','07','08')
        transform=frame(OBS/cid) if mug else None
        index={}
        for a,b in zip(spec,first):
            method=a['method']
            gen=a['gen_ms']
            if method!=C:
                rec=next(x for x in (gg if method==GG else eg[method]['results'])[view] if x['case_id']==cid)
                gen=rec['infer_moe_ms'] if method==GG else rec['infer_timings_ms']['total_ms']
            rows=sorted([r for r in a['rows'] if r['rank']],key=lambda r:r['rank'])
            valid=[r for r in rows if r['stage']=='ok']
            for r in valid:
                dg=evaluate_gt(case,gt,GraspPose6D(**r['g']),r['flip'])
                v2s[r['uid']]=dg.to_flat_dict()
                r['v2']=dg.geom_eval_v2_ok
            rank=valid[0]['rank'] if valid else None
            for k in [1,4,8,16,32,64,'all']:
                entered=rows[:len(rows) if k=='all' else k]
                stop=entered[:rank]
                budgets.append(dict(case=cid,view=view,method=method,k=k,first=rank,hit=any(r['stage']=='ok' for r in entered),
                    v2_any=any(r.get('v2') for r in entered),calls=len(stop),plan_ms=sum(r['plan_ms'] for r in stop),
                    all_calls=len(entered),all_ms=sum(r['plan_ms'] for r in entered),gen_ms=gen,screen_ms=a['screen_ms']))
            checks=[len(a['rows']),len(rows),sum('plan' in r for r in rows),len(valid),sum(r['v2'] for r in valid),
                    sum(r['rank']<=16 for r in valid),sum(r['rank']<=16 and r['v2'] for r in valid)]
            if view=='2v' and method!=C:
                h=cmp['full_pool_coverage_2v'][method][cid]
                assert checks==[h[k] for k in ['n_raw','n_s2_pass','n_ik_ok_all','n_plan_ok_all','n_v2_ok_all','n_plan_ok_top16','n_v2_ok_top16']],(cid,method,checks,h)
            winner=valid[0] if a['selected'] else {}
            summary.append(dict(case=cid,view=view,method=method,raw=checks[0],local=checks[1],q=checks[2],full=checks[3],
                v2=checks[4],top16=checks[5],top16v2=checks[6],first=rank,state=a['state'],selected=a['selected'],flip=winner.get('flip'),
                selected_v2=winner.get('v2'),physical=None,attempts=sum('plan_ms' in x for x in b['rows'])))
            for r,online in zip(a['rows'],b['rows']):
                assert r['uid']==online['uid'] and r['uid'] in store
                index[r['uid']]=(r,online)
        if not mug:
            continue
        for uid,rec in store.items():
            if not uid.startswith(cid+'__'+view+'__'):
                continue
            method=rec['method']
            hist=ev[uid]
            orig=next(e for e in hist if not e['physx_executed'])
            if uid in index:
                r,on=index[uid]
                g=GraspPose6D(**r['g']) if r['g'] else None
            else:
                g=GraspPose6D(rec['grasp_center_w'],rec['approach_dir_w'],rec['closing_dir_w'],rec['grasp_width_m'],
                    pregrasp_opening_m=rec['pregrasp_opening_m'],tcp_offset_z_m=rec['tcp_offset_z_m'])
                r=on=dict(stage=orig['eval_status'],reason=orig['reject_reason'],rank=None,flip=orig['flipped_180'])
            label=parts(g,transform,r['flip']) if g else dict(part='不足')
            labels[uid]=label
            key=(cid,view,method,label['part'])
            counter=group[key]
            counter.update(['raw',r['stage']])
            if r['rank']:
                counter['local']+=1
            if on['stage']=='unchecked':
                counter[on['reason']]+=1
            counter['executed_old']+=len(old[uid])
            counter['pass_old']+=sum(x['success'] for x in old[uid])
            joined.append(dict(uid=uid,raw_index=r.get('raw_index',rec['raw_rank']),method=method,view=view,
                part=label['part'],rank=r['rank'],online=on['stage'],online_reason=on['reason'],pool=r['stage'],reason=r['reason'],
                flip=r['flip'],v2=r.get('v2'),store=orig['eval_status'],web=web.get(uid),old_physics=[x['trial'] for x in old[uid]],
                predicted_mm=rec['grasp_width_m']*1000,pre_mm=rec['pregrasp_opening_m']*1000,
                span=label.get('span'),measured_old_mm=[x['gap'] for x in old[uid]],actual_xyz_old=None))
    csv_out(out/'mugs.csv',joined)
    csv_out(out/'funnel.csv',[dict(case=k[0],view=k[1],method=k[2],part=k[3],**v) for k,v in sorted(group.items())])
    dump(out/'labels.json',labels)
    dump(out/'post_v2.json',v2s)
    csv_out(out/'choices.csv',summary)
    csv_out(out/'budgets.csv',budgets)
    print(len(labels),len(summary),len(v2s))
    for m in [C,GG,VN,STD]:
        for v in ['1v','2v']:
            b=[r for r in budgets if r['method']==m and r['view']==v]
            print(m,v,[(sum(r['hit'] for r in b if r['k']==k),sum(r['calls'] for r in b if r['k']==k)) for k in [1,4,8,16,32,64,'all']])
    for n in ('C06','C08'):
        print(n,sum(u.startswith(n) for u in web),sum(u.startswith(n) and '__2v__' in u for u in labels))
    for part in ['单壁','整杯','外捏把手','混合','不足']:
        for m in [C,GG,VN,STD,'offline_mug_rim_probe']:
            c=sum((v for k,v in group.items() if k[-1]==part and k[2]==m),Counter())
            if c:print(part,m,dict(c))


if __name__=='__main__':
    main(Path(sys.argv[1]))
