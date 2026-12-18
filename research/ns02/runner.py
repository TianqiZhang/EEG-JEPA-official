"""One ordinary-A trajectory per process. Run from a private directory."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,time,hashlib,json,random,fcntl
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from research.train import EEGJEPA, NMETTargetSupportCollator,MASK,mask_stream,update,schedule,fingerprint,ROOT
from research.pool import Pool
from research.ns02.pack import sha

BASE=Path('pool_v1')
QUEUE=json.loads((ROOT/'research/ns02_queue.json').read_text())

def write(path,obj,torchfile=False):
    tmp=path.with_suffix('.tmp')
    if torchfile: torch.save(obj,tmp)
    else: tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(path)

def seal(hours):
    n=hours*120
    path=BASE/f'{hours}.json'
    rows=[]
    seen=set()
    x=np.memmap(BASE/'train.f32',dtype='f4',mode='r',shape=(n,19,30,200))
    h=hashlib.sha256()
    with (BASE/'ledger').open() as f:
        for line in f:
            _,person,record,_,entries=json.loads(line)
            for start,d in entries:
                v=x[len(rows)]
                assert sha(v)==d and d not in seen and np.isfinite(v).all()
                assert abs(v).max()<100 and np.ptp(v.reshape(19,-1),axis=1).min()>1e-6
                seen.add(d)
                h.update(v)
                rows.append((person,record,start))
                if len(rows)==n: break
            if len(rows)==n: break
    assert len(rows)==n
    keys=sorted((r,t) for _,r,t in rows)
    assert all(a!=b or j-i>=6000 for (a,i),(b,j) in zip(keys,keys[1:]))
    g=Counter(p for p,_,_ in rows)
    assert len(g)>=128
    report=dict(hours=hours,windows=n,groups=len(g),records=len(set(r for _,r,_ in rows)),
                seconds_quantiles=(np.percentile(list(g.values()),[0,25,50,75,100])*30).tolist(),
                data=h.hexdigest(),rows_digest=sha(json.dumps(rows).encode()))
    if path.exists(): assert json.loads(path.read_text())==dict(report,rows=[list(r) for r in rows])
    else: write(path,dict(report,rows=rows))
    print(json.dumps(report),flush=True)

class Nested:
    sample=Pool.sample
    def __init__(self,hours):
        path=BASE/f'{hours}.json'
        self.digest=sha(path.read_bytes())
        spec=json.loads(path.read_text())
        assert spec['hours']==hours and spec['windows']==hours*120==len(spec['rows'])
        assert spec['rows_digest']==sha(json.dumps(spec['rows']).encode())
        self.data=np.memmap(BASE/'train.f32',dtype='f4',mode='r',shape=(hours*120,19,30,200))
        assert sha(self.data)==spec['data']
        g={}
        for i,(p,r,t) in enumerate(spec['rows']):
            g.setdefault(p,{}).setdefault(r,[]).append(i)
        self.groups=[list(v.values()) for v in g.values()]
        assert len(self.groups)==spec['groups']>=128

def exact_zero(module,args):
    x,mask=args
    assert not module.mask_encoding.requires_grad
    return (x.masked_fill((mask==1).unsqueeze(-1),0.),None) if mask is not None else args

def build(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    m=EEGJEPA().cuda().train()
    assert not m.context_encoder.patch_embedding.mask_encoding.count_nonzero()
    m.context_encoder.patch_embedding.register_forward_pre_hook(exact_zero)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],weight_decay=.05)
    return m,opt

def save(path,cfg,m,opt,k):
    write(path,dict(cfg=cfg,model=m.state_dict(),opt=opt.state_dict(),step=k,
          cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),np=np.random.get_state(),
          py=random.getstate()),True)

def load(path,cfg,m,opt):
    s=torch.load(path,map_location='cpu',weights_only=False)
    assert s['cfg']==cfg
    m.load_state_dict(s['model'])
    opt.load_state_dict(s['opt'])
    torch.set_rng_state(s['cpu'])
    torch.cuda.set_rng_state(s['gpu'])
    np.random.set_state(s['np'])
    random.setstate(s['py'])
    return s['step']

def train(tag,trial=False,stop=None):
    name,s=tag.split('.')
    s=int(s)
    cell,=[v for v in QUEUE['cells'] if v['id']==name]
    assert s in QUEUE['seeds']
    total=cell['steps']
    limit=stop or total
    assert limit<=total and (trial or limit==total)
    out=Path('check' if trial else 'runs')/tag
    out.mkdir(exist_ok=True,parents=True)
    lock=(out/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pool=Nested(cell['hours'])
    model,opt=build(s)
    init=fingerprint(*model.state_dict().values())
    cfg=dict(tag=tag,init=init,pool=pool.digest,total=total,version=str(torch.__version__),
             code=sha(Path(__file__).read_bytes()))
    if not trial:
        passed=json.loads(Path('verified.json').read_text())
        assert passed['code']==cfg['code'] and passed['passed']
        assert json.loads(Path('locked.json').read_text())[str(cell['hours'])]==cfg['pool']
    cursor=0
    last=out/'last.pt'
    if last.exists(): cursor=load(last,cfg,model,opt)
    if not cursor:
        write(out/'config.json',cfg)
        write(out/'student-0.pt',model.context_encoder.state_dict(),True)
    trace=out/'trace.jsonl'
    if trace.exists():
        with trace.open('rb') as f:
            for j in range(cursor): assert json.loads(f.readline())['step']==j+1
            extra=f.read()
            offset=f.tell()-len(extra)
        if extra:
            (out/f'interrupted-{time.time_ns()}').write_bytes(extra)
            with trace.open('rb+') as f: f.truncate(offset)
    else: assert cursor==0
    stream=mask_stream(s,128,cursor,limit,4) if cursor<limit else None
    torch.cuda.reset_peak_memory_stats()
    with trace.open('a') as f:
        for i in range(cursor+1,limit+1):
            tic=time.perf_counter()
            base=s*10**7+i*10
            ix,x=pool.sample(base,128)
            step,c,t=next(stream)
            assert i==step
            fp=fingerprint(ix,c,t)
            cfgstep=schedule(i,total)
            inp=x.cuda()/100
            io=time.perf_counter()-tic
            log=update(model,opt,inp,c.cuda(),t.cuda(),cfgstep,'A',0,base+2,True)
            torch.cuda.synchronize()
            row=dict(step=i,batch=fp,samples=ix.tolist(),io=io,seconds=time.perf_counter()-tic,
                     peak=torch.cuda.max_memory_allocated(),**cfgstep,**log)
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            if i in QUEUE['eval_steps'] or i==total:
                write(out/f'student-{i}.pt',model.context_encoder.state_dict(),True)
            if i%2000==0 or i==limit:
                save(last,cfg,model,opt,i)
            if i%200==0 or i==1: print(tag,i,log['loss'],row['seconds'],flush=True)
    if limit==total: write(out/'complete.json',cfg)

def equal(a,b):
    if isinstance(a,torch.Tensor): assert torch.equal(a,b)
    elif isinstance(a,np.ndarray): np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: equal(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        for x,y in zip(a,b,strict=True): equal(x,y)
    else: assert a==b

def verify():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    train('A0.42',True,37)
    out=Path('check/A0.42')
    snap=out/'last.pt'
    # Compare an uninterrupted trajectory with a separate 37+63 replay.
    out.rename(Path('check/interrupted'))
    train('A0.42',True,100)
    out.rename(Path('check/continuous'))
    Path('check/interrupted').rename(out)
    train('A0.42',True,100)
    ref=Path('check/continuous')
    equal(*[torch.load(p/'last.pt',map_location='cpu',weights_only=False) for p in (out,ref)])
    rows=[]
    for p in (out,ref):
        logs=list(map(json.loads,(p/'trace.jsonl').read_text().splitlines()))
        for r in logs:
            for key in ('io','seconds','peak'): del r[key]
        assert [v['step'] for v in logs]==list(range(1,101))
        rows.append(logs)
    equal(*rows)
    pool=Nested(100)
    ix,x=pool.sample(420000010,128)
    torch.manual_seed(420000011)
    _,c,t=NMETTargetSupportCollator(**MASK)(list(x))
    assert fingerprint(ix,c[0],t[0])==logs[0]['batch']
    # Standard indexed write requires nondeterministic mode in torch 2.2.
    torch.use_deterministic_algorithms(False)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.manual_seed(42)
    m=EEGJEPA().cuda().train()
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],weight_decay=.05)
    args=(x.cuda()/100,c[0].cuda(),t[0].cuda(),schedule(1,4000),'A',0,420000012,True)
    a=update(m,opt,*args)
    fresh,o=build(42)
    b=update(fresh,o,*args)
    err=max((m.state_dict()[k].float()-w.float()).abs().max().item() for k,w in fresh.state_dict().items())
    assert abs(a['loss']-b['loss'])<1e-5 and err<1e-5,(a,b,err)
    proof=dict(passed=True,code=sha(Path(__file__).read_bytes()),batch=logs[0]['batch'],
               old=a['loss'],new=b['loss'],max_update_error=err,steps=len(logs))
    write(Path('verified.json'),proof)
    print(proof)

if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='seal': seal(int(sys.argv[2]))
    elif sys.argv[1]=='verify': verify()
    else: train(sys.argv[1])
