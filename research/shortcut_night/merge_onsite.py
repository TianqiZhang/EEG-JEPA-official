"""Accept only independent, paired summaries. Verify control replay before appending."""
import csv,sys
from pathlib import Path
import numpy as np
from summarize import save

def table(folder,name):
    with (folder/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))

def index(rows,fields):
    d = {tuple(r[k] for k in fields):r for r in rows}
    assert len(rows)==len(d)
    return d

def check(local,host):
    keys = ['task','arm','step','head','budget']
    a,b = [index(table(d,'transfer'),keys) for d in (local,host)]
    rows = []
    for k,r in a.items():
        task,arm,step,head,budget = k
        if arm not in ('A','baseline') or step not in ('0','4000'):
            continue
        q = b[k]
        assert r['n']==q['n']
        err = max(abs(float(r[v])-float(q[v])) for v in ('s42','s137','s3072','mean','low','high'))
        rows.append(dict(task=task,arm=arm,step=step,head=head,budget=budget,max_pp=err))
    assert len(rows)>400
    main = [r['max_pp'] for r in rows if r['head'] in ('Z12','F') and r['budget']=='16']
    print('anchor rows',len(rows),'main max pp',max(main),'all max pp',max(r['max_pp'] for r in rows))
    assert max(main)<.1
    save(local,'anchor_replay',rows)

def combine(local,host):
    check(local,host)
    for name,fields in [('transfer',['task','arm','step','head','budget']),
                        ('transfer_paired',['task','comparison','step','head','budget']),
                        ('coverage',['seed','arm','step','unit'])]:
        a,b = [index(table(d,name),fields) for d in (local,host)]
        for k,r in b.items():
            if name=='coverage':
                assert k in a and r['status']=='verified' and k[3].startswith('transfer-')
            elif not (k[1] in ('Fixed','Anew') or k[1].startswith(('Fixed-','Anew-'))):
                continue
            a[k] = r
        if name=='coverage':
            missing = [k for k,r in a.items() if r['status']!='verified']
            print('remaining',len(missing),missing[:4])
        save(local,name,list(a.values()))

def mechanism(local,host):
    if (host/'template_gain.csv').exists():
        fields = ['step','arm_or_contrast','metric']
        gains = {**index(table(local,'template_gain'),fields),**index(table(host,'template_gain'),fields)}
        save(local,'template_gain',list(gains.values()))
    if (host/'invariance.csv').exists():
        save(local,'invariance',table(host,'invariance'))
    for name in ('main','geo1','spectral','probe','main_paired','geo1_paired','spectral_paired','aligned','aligned_paired','triple','coverage'):
        if name=='coverage':
            fields = ['seed','arm','step','unit']
            other = 'diagnosed'
        elif name.endswith('_paired'):
            fields = ['step','comparison','metric']
            other = name
        else:
            fields = ['step','arm','layer','metric']
            other = name
        if not (host/f'{other}.csv').exists():
            continue
        a = index(table(local,name),fields) if (local/f'{name}.csv').exists() else {}
        b = index(table(host,other),fields)
        if name=='coverage':
            save(local,'supplement',[r for k,r in b.items() if k[3] in ('aligned','triple')])
        for k,r in b.items():
            if name=='coverage':
                if k[3] in ('aligned','triple'):
                    continue
                assert k in a and r['status']=='verified'
                if a[k]['status']!='verified':
                    a[k] = r
            elif name=='spectral' and k[:2]==('4000','B'):
                a[k] = r
            elif name=='spectral_paired' and k[:2]==('4000','B-A'):
                a[k] = r
            elif k not in a:
                a[k] = r
        save(local,name,list(a.values()))

if __name__=='__main__':
    local,host = map(Path,sys.argv[1:3])
    if '--check' in sys.argv:
        check(local,host)
    else:
        mechanism(local,host)
        combine(local,host)
        if '--strict' in sys.argv:
            coverage = table(local,'coverage')
            extras = table(local,'supplement')
            assert sum(r['unit']=='aligned' for r in extras)==95
            assert sum(r['unit']=='triple' for r in extras)==27
            assert len(coverage)==1142 and all(r['status']=='verified' for r in coverage)
