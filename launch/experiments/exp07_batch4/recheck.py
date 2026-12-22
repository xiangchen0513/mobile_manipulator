"""独立重放新推理池。不同种子的候选 ID 用文件名限定。"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from online import OBS,env_for,observation,dump,evaluate
from fixtures import synth
from mobile_manipulator.perception.grasp_interface import GraspCandidateProposal


def job(src):
    out=src.parent.parent
    dst=out/'recheck'/src.name
    if dst.exists():
        return
    data=json.loads(src.read_text())
    key,view=data['key'],data['view']
    case,env=synth(out,key) if key.startswith('F') else env_for(next(OBS.glob(key+'*')),view)
    obs=observation(env)
    assert data['cloud_sha']==hashlib.sha256(obs.target_points_w.tobytes()).hexdigest()
    props=[GraspCandidateProposal(**r) for r in data['proposals']]
    result=evaluate(case,env,obs,data['method'],props,view,key.startswith('F') or view=='left')
    result.update(seed=data['seed'],gen_ms=data['gen_ms'])
    dump(dst,result)
    print(src.name,result['selected'],sum(r['stage']=='ok' for r in result['rows']),flush=True)


if __name__=='__main__':
    out=Path(sys.argv[1])
    (out/'recheck').mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(job,[p for p in sorted((out/'fresh').glob('*.json')) if not p.stem.endswith('42r')]))
