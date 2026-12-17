"""Reduce private arrays into anonymous estimates. One person is the sampling unit."""
import hashlib, json, sys, csv, warnings
from pathlib import Path
from functools import lru_cache
import numpy as np

SEEDS = (42,137,3072)
DIFF = {'R-A':{'R':1,'A':-1},'G-Q':{'G':1,'Q':-1},'RG-RQ':{'RG':1,'RQ':-1},
        'RG-A':{'RG':1,'A':-1},'interaction':{'RG':1,'RQ':-1,'G':-1,'Q':1},
        'RMS-A':{'RMS':1,'A':-1},'RMS-R':{'RMS':1,'R':-1},
        'Q-A':{'Q':1,'A':-1},'G-A':{'G':1,'A':-1},'RQ-A':{'RQ':1,'A':-1},
        'A-init':{'A':1,'init':-1},'B-A':{'B':1,'A':-1},
        'Fixed-A':{'Fixed':1,'A':-1},'Fixed-RMS':{'Fixed':1,'RMS':-1}}

# Explicit matched continuation. Keep legacy-A contrasts visibly separate.
for _arm in ['R','G','Q','RG','RQ','RMS','Fixed']:
    DIFF[_arm+'-Ahost'] = {_arm:1,'Ahost':-1}
DIFF['Fixed-Anew'] = {'Fixed':1,'Anew':-1}
DIFF['Anew-A'] = {'Anew':1,'A':-1}
DIFF['Ahost-A'] = {'Ahost':1,'A':-1}
DIFF['Ahost-init'] = {'Ahost':1,'init':-1}

def mean(a,axis):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.nanmean(a,axis=axis,dtype=np.float64)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(p):
    tag = json.loads(p.with_suffix('.json').read_text())
    assert tag['output']==sha(p)
    with np.load(p) as z:
        return dict(z)

def save(folder,name,rows):
    if not rows:
        return
    tmp = folder/(name+'.tmp')
    with tmp.open('w',newline='') as f:
        writer = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:(round(float(v),8) if np.isfinite(v) else 'NA') if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    tmp.replace(folder/(name+'.csv'))

@lru_cache(24)
def resample(n):
    # Multiplicity matrix equals paired resampling of a vector of subject means.
    ix = np.random.default_rng(9000).integers(n,size=(2000,n))
    return np.array([np.bincount(i,minlength=n) for i in ix],dtype=float)/n

def interval(a,seeds,den=None):
    # a is seed x person. Complete cases across seeds, optional ratio of means.
    ok = np.isfinite(a).all(0)
    if den is not None:
        ok &= np.isfinite(den).all(0)
    a = a[:,ok]
    n = ok.sum()
    result = {f's{s}':np.nan for s in SEEDS}
    if n:
        avg = a.mean(0)
        estimate,boot,point = avg.mean(),resample(n)@avg,a.mean(1)
        if den is not None:
            d = den[:,ok]
            db = resample(n)@d.mean(0)
            if d.mean()<1e-12 or (db<1e-12).any():
                estimate,boot,point = np.nan,np.full(2000,np.nan),np.full(len(seeds),np.nan)
            else:
                estimate,boot,point = estimate/d.mean(),boot/db,point/d.mean(1)
        low,high = np.quantile(boot,[.025,.975])
        result.update({f's{s}':v for s,v in zip(seeds,point)})
    else:
        estimate=low=high=np.nan
    return dict(n=n,mean=estimate,low=low,high=high,**result)

def combine(z,mode):
    if mode=='main':
        for donor in ['other','nn','far','cross','hother','hfar','visible']:
            for k in list(z):
                if k.startswith(donor+'0_'):
                    suffix = k[len(donor)+1:]
                    z[donor+suffix] = np.mean([z[donor+str(i)+suffix] for i in range(3)],axis=0)
        for k in ['other','nn','far','cross','other0','other1','other2','zero']:
            if k+'_loss' in z:
                z[k+'_delta'] = z[k+'_loss']-z['true_loss']
        for k in ['other','far']:
            z['h'+k+'_template'] = z['h'+k+'_raw']-z['h'+k+'_corrected']
        ok = np.isfinite(z['visible_distance'])
        z['paired_hidden'] = np.where(ok,z['hother_distance'],np.nan)
        z['hidden_visible'] = z['paired_hidden']-z['visible_distance']
        z['common_other'] = np.where(np.isfinite(z['far_loss']),z['other_loss'],np.nan)
        z['far_other'] = z['far_loss']-z['other_loss']
        z['common_amp'] = np.where(np.isfinite(z['far_loss']),z['other_amp'],np.nan)
        z['paired_far'] = z['far_loss']-z['true_loss']
        z['common_true'] = np.where(np.isfinite(z['far_loss']),z['true_loss'],np.nan)
        z['near_other'] = z['nn_loss']-z['other_loss']
        z['common_hother'] = np.where(np.isfinite(z['hfar_corrected']),z['hother_corrected'],np.nan)
        z['jump_change'] = z['hother_jump']-z['hother_natural']
        for k in list(z):
            if any(str(i)+'_' in k for i in range(3)) and not k.endswith('_delta'):
                del z[k]
    if mode=='spectral':
        for k in list(z):
            if k.endswith('_loss') and k!='true_loss':
                z[k[:-4]+'delta'] = z[k]-z['true_loss']
    return z

def aggregate(z,who):
    # M x W x L -> first masks on each window, then within-person mean.
    keys = list(z)
    values = np.stack([z[k] for k in keys])
    a = mean(values,1)
    valid = np.isfinite(a).all(-1)
    groups,inv = np.unique(who,return_inverse=True)
    a = np.concatenate([a,a.mean(-1,keepdims=True)],-1)
    out = np.zeros((len(groups),len(keys),5))
    n = np.zeros_like(out)
    np.add.at(out,inv,np.nan_to_num(a).transpose(1,0,2))
    np.add.at(n,inv,np.isfinite(a).transpose(1,0,2))
    y = np.divide(out,n,out=np.full_like(n,np.nan),where=n>0)
    return {k:(y[:,i].T,int(valid[i].sum()),int(np.isfinite(values[i]).all(-1).sum())) for i,k in enumerate(keys)}

def panels(root,folder):
    paths = {}
    for directory in [root/folder,root/'backup'/folder]+([root/'probe_cpu'] if folder=='probe' else []):
        for path in sorted(directory.glob('*.npz')):
            if path.with_suffix('.json').exists() and not path.name.endswith('.part.npz'):
                paths[path.stem] = path
    for stem,path in sorted(paths.items()):
        seed,arm,step = stem.split('-')
        yield int(seed),arm,int(step),path

def diagnostics(root,out,task,mode):
    folder = mode if task=='train' else task+'-'+mode
    who = np.load(root/('population.npz' if task=='train' else task+'-panel.npz'))['who']
    data,rows,contrasts = {},[],[]
    for seed,arm,step,p in panels(root,folder):
        z = combine(read(p),mode)
        reduced = aggregate(z,who)
        data.setdefault((arm,step),{})[seed] = reduced
    for (arm,step),group in data.items():
        seeds = sorted(group)
        if len(seeds)<3 and arm!='B':
            continue
        for name in list(group[seeds[0]])+(['skill','hidden_fraction'] if mode=='main' else (['skill'] if mode=='aligned' else [])):
            den = None
            key = {'skill':'joint_loss','hidden_fraction':'hother_distance'}.get(name,name)
            if name=='skill' and mode=='aligned':
                key = 'zero_loss'
            a = np.stack([group[s][key][0] for s in seeds])
            windows,valid = group[seeds[0]][key][1:]
            if name=='skill':
                den = a
                a = a-np.stack([group[s]['true_loss'][0] for s in seeds])
            if name=='hidden_fraction':
                den = np.stack([group[s]['hother_whole'][0] for s in seeds])
            for j,layer in enumerate([3,6,9,12,'mean']):
                row = interval(a[:,j],seeds,den[:,j] if den is not None else None)
                rows.append(dict(task=task,arm=arm,step=step,layer=layer,metric=name,
                                 windows=windows,mask_windows=valid,**row))
    for step in sorted(set(t for a,t in data)):
        for name,terms in DIFF.items():
            seeds = [s for s in SEEDS if all(s in data.get((a,step),{}) for a in terms)]
            if not seeds or (len(seeds)<3 and name!='B-A'):
                continue
            for k in ['other_delta','hother_corrected','hother_distance','union_delta','spatial_delta',
                      'temporal_delta','true_center','true_loss','shared_delta','independent_delta']:
                if k not in data[next(iter(terms)),step][seeds[0]]:
                    continue
                v = np.stack([sum(w*data[a,step][s][k][0][-1] for a,w in terms.items()) for s in seeds])
                contrasts.append(dict(task=task,step=step,comparison=name,metric=k,**interval(v,seeds)))
    save(out,folder,rows)
    save(out,folder+'_paired',contrasts)

def probes(root,out,task,mode='probe'):
    folder = mode if task=='train' else task+'-'+mode
    data,rows = {},[]
    for seed,arm,step,p in panels(root,folder):
        z = read(p)
        data.setdefault((arm,step),{})[seed] = z
    for (arm,step),group in data.items():
        seeds = sorted(group)
        if len(seeds)<3 and arm!='B':
            continue
        first = group[seeds[0]]
        for k,v in first.items():
            if v.shape!=(4,):
                continue
            vals = np.stack([group[s][k] for s in seeds])
            for i,l in enumerate([3,6,9,12,'mean']):
                a = vals[:,i] if i<4 else vals.mean(1)
                rows.append(dict(arm=arm,step=step,layer=l,metric=k,ref=first['count'][0],test=first['count'][1],
                                 mean=a.mean(),**{f's{s}':a[seeds.index(s)] if s in seeds else np.nan for s in SEEDS}))
    save(out,folder,rows)

def transfer(root,out):
    rows,comparisons = [],[]
    for task in ('eyes','sleep','mi','mi_pre','words','words_pre'):
        data = {}
        for p in sorted((root/'transfer').glob(f'*-{task}.npz')):
            s,a,t,_ = p.stem.split('-')
            d = read(p)
            for key,z in d.items():
                h,k = key.split('_')
                data.setdefault((a,int(t),h,k),{})[int(s)] = z.mean(0)
        def get(a,t,h,k):
            if a=='init':
                a,t = 'A',0
            return data.get((a,t,h,k),{})
        for (a,t,h,k),bank in data.items():
            seeds = sorted(bank)
            if len(seeds)<3 and a!='B':
                continue
            if h=='F' and (a!='A' or t!=0):
                continue
            rows.append(dict(task=task,arm='baseline' if h=='F' else a,step=t,head=h,budget=k,
                             **interval(np.stack([bank[s] for s in seeds]),seeds)))
        for t in [100,500,1000,2000,4000]:
            for h in ['Z12','Z3','Z6','Z9','H12','U12','H3','H6','H9']:
                for k in ['4','16','64','all']:
                    for name,terms in DIFF.items():
                        seeds = [s for s in SEEDS if all(s in get(a,t,h,k) for a in terms)]
                        if not seeds or (len(seeds)<3 and name!='B-A'):
                            continue
                        z = np.stack([sum(w*get(a,t,h,k)[s] for a,w in terms.items()) for s in seeds])
                        comparisons.append(dict(task=task,step=t,head=h,budget=k,comparison=name,**interval(z,seeds)))
                    if h=='H12':
                        for a in ['A','R','Q','G','RG','RQ','RMS','Fixed','init','B','Ahost','Anew']:
                            bank = get(a,t,h,k)
                            seeds = sorted(bank)
                            if not seeds or (len(seeds)<3 and a!='B'):
                                continue
                            for term,base in [('F',get('A',0,'F',k)),('H0',get('A',0,h,k))]:
                                z = np.stack([bank[s]-base[s] for s in seeds])
                                comparisons.append(dict(task=task,step=t,head=h,budget=k,comparison=a+'-vs-'+term,**interval(z,seeds)))
        for contrast,terms in [('G-Q',{'G':1,'Q':-1}),('RG-RQ',{'RG':1,'RQ':-1}),('R-A',{'R':1,'A':-1}),('G-A',{'G':1,'A':-1})]:
            for h in ['Z12','H12']:
                for k in ['4','16','64','all']:
                    def pair(t,s):
                        return sum(weight*get('Ahost' if arm=='A' and t==4000 else arm,t,h,k)[s] for arm,weight in terms.items())
                    try:
                        z = np.stack([pair(4000,s)-pair(1000,s) for s in SEEDS])
                    except KeyError:
                        continue
                    comparisons.append(dict(task=task,step=4000,head=h,budget=k,comparison='change_'+contrast,**interval(z,SEEDS)))
    save(out,'transfer',rows)
    save(out,'transfer_paired',comparisons)

def main(root,out):
    out.mkdir(exist_ok=True)
    for task in ['train','eyes','sleep']:
        for mode in ['main','geo1','geo2','spectral','boundary','matched']:
            diagnostics(root,out,task,mode)
        probes(root,out,task)
    probes(root,out,"train","disjoint")
    probes(root,out,"train","triple")
    transfer(root,out)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
