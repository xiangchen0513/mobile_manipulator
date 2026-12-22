import sys
from common7 import *
def prepare(out):
    dst=out/'phys'
    dst.mkdir(exist_ok=True)
    cfg=read(Path(__file__).with_name('drive.json'))
    trials=[]
    for key in cfg['runs']:
        tag=key.split('_',1)[1]
        t=next(t for t in read(X/'bundle.json')['trials'] if t['trial_id']=='cu_'+tag)
        assert read(X/'safety.json')[t['trial_id']]['safe']
        trials.append(dict(t,trial_id=key,dry=not key.startswith('pair'),tag=tag))
    dump(dst/'bundle.json',dict(trials=trials))
    dump(dst/'drive.json',cfg)
if __name__=='__main__':
    prepare(Path(sys.argv[1]))
