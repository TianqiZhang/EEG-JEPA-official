"""Independent delivery checks. Uses only public aggregates and the locked design."""
import sys
from pathlib import Path
import numpy as np
from coverage_table import design
from merge_onsite import table,index

def check(root):
    core = index(table(root,'coverage'),['seed','arm','step','unit'])
    planned = {tuple(map(str,r)) for r in design()}
    assert core.keys()==planned and all(r['status']=='verified' for r in core.values())
    extra = index(table(root,'supplement'),['seed','arm','step','unit'])
    dev = index(table(root,'dev_extra'),['seed','arm','step','unit'])
    assert len(dev)==24 and not set(core).intersection(dev)
    assert all(r['status']=='verified' for r in dev.values())
    models = {k[:3] for k in core if k[3]=='main'}
    assert {k[:3] for k in extra if k[3]=='aligned'}==models
    assert {k[:3] for k in extra if k[3]=='triple'}=={k for k in models if k[2]=='4000' and k[1] not in ('A','B')}
    assert all(r['status']=='verified' for r in extra.values())
    for name,n in dict(health=126,train100=1050,smoke=48,inventory=24,screen=20,anchor_replay=575).items():
        assert len(table(root,name))==n,name
    assert not any(r['flag']!='False' for r in table(root,'health'))
    arms = {(a,t) for s,a,t in models}
    dz = {}
    for name,metric in dict(main='true_loss',probe='teacher_fixed',geo1='union_delta',
                            spectral='shared_delta',aligned='true_loss').items():
        z = index(table(root,name),['arm','step','layer','metric'])
        assert set(k[:2] for k in z)==arms,name
        for s,a,t in models:
            for layer in ('3','6','9','12','mean'):
                assert np.isfinite(float(z[a,t,layer,metric]['s'+s])),(name,s,a,t,layer)
        dz[name] = z
    err = max(abs(float(dz['aligned'][a,t,'mean','true_loss']['mean'])-
                  float(dz['main'][a,t,'mean','true_loss']['mean']))
              for a,t in arms if a in ('A','Q','G','Ahost','Anew','B'))
    assert err<1e-5,err
    z = index(table(root,'transfer'),['task','arm','step','head','budget'])
    for s,a,t in models:
        for task in ('eyes','sleep','words','mi','words_pre','mi_pre'):
            for budget in ('4','16','64','all'):
                if task=='eyes' and budget=='64':
                    continue
                for layer in ('3','6','9','12'):
                    for mode in ('Z','U','H'):
                        assert np.isfinite(float(z[task,a,t,mode+layer,budget]['s'+s]))
    print('states',len(models),'core',len(core),'extra',len(extra)+len(dev),'loss_identity',err)

if __name__=='__main__':
    check(Path(sys.argv[1]))
