"""Output aggregate-only training progress and exposure."""
import time,json,sys
from pathlib import Path
import numpy as np

def snapshot():
    out=[]
    for p in sorted(Path('runs').glob('A*')):
        if not (p/'config.json').exists(): continue
        cfg=json.loads((p/'config.json').read_text())
        name,seed=p.name.split('.')
        hours=500 if name=='A6' else next(v['hours'] for v in json.loads(Path(__file__).with_name('actual.json').read_text())['cells'] if v['id']==name)
        spec=json.loads(Path('pool_v1',str(hours)+'.json').read_text())
        counts=np.zeros(spec['windows'],dtype=int)
        step=0
        t=io=peak=0
        loss=[]
        with (p/'trace.jsonl').open() as f:
            for line in f:
                if not line.endswith('\n'): break
                row=json.loads(line)
                step+=1
                assert step==row['step'] and len(row['samples'])==128
                counts[row['samples']]+=1
                t+=row['seconds']
                io+=row['io']
                peak=max(peak,row['peak'])
                loss.append(row['loss'])
        if not step: continue
        assert counts.sum()==step*128 and np.isfinite(loss).all()
        used=np.flatnonzero(counts)
        out.append(dict(tag=p.name,hours=hours,step=step,target=cfg['total'],
                   done=(p/'complete.json').exists(),groups=len({spec['rows'][i][0] for i in used}),
                   unique=len(used),visits_p50_p95_max=np.percentile(counts,[50,95,100]).tolist(),
                   seconds=round(t,2),gpu_hours=round(t/3600,3),windows_sec=round(128*step/t,2),
                   wait_ms=round(io*1000/step,2),peak_mb=round(peak/1e6,1),
                   loss_last100=round(float(np.mean(loss[-100:])),6)))
    return out

if __name__=='__main__':
    print(json.dumps(snapshot()))
