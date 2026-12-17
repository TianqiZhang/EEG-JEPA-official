"""CPU DEV controls, no additional data sources. The MI cue interval is not in the cache."""
from transfer_night import *
from summarize import interval, save

def run(root,out):
    rows = []
    work = root/'night'/'readout_controls'
    work.mkdir(exist_ok=True)
    for task in ['eyes','sleep','mi','words']:
        x,fit,design,y,test = dataset(root,task)
        ids = design['16']
        post = x[:,-1]
        def ba(v,alpha=1.):
            v = v.reshape(len(v),-1)
            z = []
            for i in ids:
                k = ns.kernel(v,i,test)
                p = ns.predict(k,y[i],alpha)
                z.append((p==y[test]).reshape((~fit).sum(),-1).mean(1)*100)
            return np.stack(z)
        if task in ('eyes','sleep'):
            v = np.stack([stats(w)[1] for w in post])
            values = dict(bands=ba(v),F=ba(v),F2=ba(v,2))
        else:
            v = post.reshape(len(x),-1)
            offset = np.random.default_rng(20261218).integers(post.shape[-1],size=(len(x),1,1))
            shift = np.take_along_axis(post,(np.arange(post.shape[-1])-offset)%post.shape[-1],2)
            power = abs(np.fft.rfft(post.astype(float)))**2
            f = np.fft.rfftfreq(post.shape[-1],1/200)
            bands = np.log(np.concatenate([power[:,:,(f>=a)&(f<b)].mean(2) for a,b in
                                    [(1,4),(4,8),(8,13),(13,30),(30,45)]],1)+1e-12)
            values = dict(F=ba(v),F2=ba(v,2),pre=ba(x[:,0]),shifted=ba(shift),bands=ba(bands))
            if task=='words':
                with np.load(root/'ns01words/data.npz') as data:
                    meta = data['meta'].reshape(len(x),4)
                ok,_ = ev.controls(x,meta,ids,test,y,work)
                assert ok
                with np.load(root/'ns01score/controls.npz') as old, np.load(work/'controls.npz') as new:
                    assert all(np.array_equal(old[k],new[k]) for k in old.files)
                    for k in ('history','Q0','Q1','Q2','Q3'):
                        values[k] = new[k][0]
                    for k in ('pre','shifted','post'):
                        assert np.array_equal(new[k][0],values['F' if k=='post' else k])
            else:
                starts = np.array([r[-1] for r in json.loads((root/'mi/ledger.json').read_text())]).reshape(len(fit),16)
                order = starts.argsort(1).argsort(1)
                times = np.sort(starts,axis=1)
                gaps = np.diff(times,axis=1,prepend=times[:,:1])
                meta = np.stack([starts,order,np.take_along_axis(gaps,order,1)],2).reshape(len(x),3)
                values['history'] = ba(meta)
        ref = np.load(root/f'night/transfer/42-A-4000-{task}.npz')
        assert np.array_equal(ref['F_16'],values['F'])
        values['chance'] = np.full_like(values['F'],50.)
        np.savez(work/f'{task}.npz',**values)
        for k,value in values.items():
            for label,arr in [(k,value),('F-minus-'+k,values['F']-value)]:
                row = interval(arr.mean(0,keepdims=True),[42])
                rows.append(dict(task=task,feature=label,**{k:row[k] for k in ('n','mean','low','high')}))
    save(out,'controls',rows)

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
