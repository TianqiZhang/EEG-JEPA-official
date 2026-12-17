"""Only for a compute-host change. Resume ALL arms including a matched A from step 1000."""
import random
from night import *
from standby import inputs, state
from replay_masks import checksum

def exact_zero(module,args):
    # Torch 2.2 deterministic boolean indexed writes fail on broadcasted constants.
    # Only the deterministic smoke test uses this equivalent non-in-place expression.
    x,mask = args
    assert not module.mask_encoding.requires_grad and module.mask_encoding.count_nonzero()==0
    return x.masked_fill((mask==1).unsqueeze(-1),0.),None

def start(seed,arm,source):
    p = source/f'{seed}-{arm}.pt'
    assert sha(p)==(source/f'{seed}-{arm}.sha').read_text().strip()
    d = torch.load(p,map_location='cpu',weights_only=False)
    c = d['cfg']
    assert (d['step'],c['seed'],c['arm'])==(1000,seed,arm)
    assert c.get('pool',c.get('train'))==json.loads(POOL.read_text())['original']
    return d

def train_again(seed,arm,stop,check=False):
    start_time = time.time()
    if check:
        import os
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.cuda.set_per_process_memory_fraction(.85)
    pack,pool = inputs()
    manifest = json.loads(Path(f'portable/{seed}.json').read_text())
    cache_sha = json.loads(Path('portable/masks.json').read_text())[str(seed)]
    assert cache_sha==checksum(seed)
    out = Path('smoke' if check else 'standby')/f'{seed}-{arm}'
    out.mkdir(exist_ok=True,parents=True)
    initial = start(seed,arm,Path('bridge'))
    cfg = dict(arm=arm,seed=seed,original=pack['pool'],pool=pool.digest,code=sha(__file__),
               masks=cache_sha,source=sha(Path(f'bridge/{seed}-{arm}.pt')),runtime=str(torch.__version__))
    cursor = max([t for t in (2000,4000) if (out/f'step-{t}.pt').exists()]+[1000])
    if cursor>=stop:
        return
    if cursor>1000:
        initial = torch.load(out/f'step-{cursor}.pt',map_location='cpu',weights_only=False)
        assert initial['cfg']==cfg
    net = EEGJEPA().cuda().train()
    model = Treatment(net,arm)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],weight_decay=.05)
    def restore(d):
        net.load_state_dict(d['model'],strict=True)
        opt.load_state_dict(d['optimizer'])
    restore(initial)
    hx = pool.sample(20261217,128)[1].cuda()/100
    anchor = EEGJEPA().cuda()
    path = out/'trace.jsonl'
    if path.exists():
        rows = path.read_bytes().splitlines(True)[:cursor-1000]
        assert len(rows)==cursor-1000
        path.rename(out/f'previous-{time.time_ns()}')
        path.write_bytes(b''.join(rows))
    if not check:
        proof = json.loads((Path('smoke')/f'{seed}-{arm}'/'done.json').read_text())
        assert proof['cfg']==cfg
    with path.open('a') as f:
        for i in range(cursor+1,stop+1):
            tic = time.time()
            stream = seed*10**7+i*10
            ix,x = pool.sample(stream,128)
            old,c,t = batch(seed,i,arm)
            fp = fingerprint(ix,old,t)
            ref = manifest['trace'][i-1]
            assert fp==ref['batch']
            w = [compute_min_distances(v,t,30).float().rsqrt().mean() for v in (old,c)]
            def step():
                return update(model,opt,x.cuda()/100,c,t,schedule(i,4000),'A',0,stream+2,True)
            if check and i==1001:
                handle = net.context_encoder.patch_embedding.register_forward_pre_hook(exact_zero)
                torch.use_deterministic_algorithms(True)
            try:
                log = step()
            except Exception:
                atomic(out/'failure.json',dict(step=i,**cfg))
                raise
            if i==1001 and check:
                after = {k:v.clone() for k,v in net.state_dict().items()}
                restore(torch.load(Path(f'bridge/{seed}-{arm}.pt'),map_location='cpu',weights_only=False))
                rerun = step()
                by_key = {k:(after[k]-v).abs().max().item() for k,v in net.state_dict().items()}
                err = max(by_key.values())
                print('largest', sorted(by_key.items(),key=lambda z:-z[1])[:4],flush=True)
                log['resume_max'] = err
                print("repeat",err,log["loss"],rerun["loss"],ref["loss"],flush=True)
                torch.use_deterministic_algorithms(False)
                handle.remove()
                assert err<1e-5 and abs(log['loss']-rerun['loss'])<1e-5
            if arm=='A':
                log['diff'] = abs(log['loss']-ref['loss'])
            log.update(step=i,batch=fp,delete=1-c.size(1)/old.size(1),rms=model.rms.tolist(),
                       weights=[v.item() for v in w],peak=torch.cuda.max_memory_allocated(),seconds=time.time()-tic)
            if i in STEPS:
                anchor.load_state_dict(state(f'{seed}-A-{i}')[0])
                log['health'],log['anchor'] = health(net,hx),health(anchor,hx)
                log['flag'] = log['health'][0]>.99 and log['health'][1]<.2*log['anchor'][1]
            print(json.dumps(log,allow_nan=False),file=f,flush=True)
            if i in STEPS:
                tmp = out/'next.pt'
                torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),cfg=cfg,step=i,
                                rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),tmp)
                tmp.replace(out/f'step-{i}.pt')
                if log['flag']:
                    raise RuntimeError('review health before resuming')
            if check or i%100==0:
                print(i,log['loss'],log.get('diff'),time.time()-start_time,flush=True)
    atomic(out/'done.json',dict(cfg=cfg,step=stop,trace=sha(path),seconds=time.time()-start_time))

if __name__=='__main__':
    seed,arm = int(sys.argv[1]),sys.argv[2]
    train_again(seed,arm,1020,True)
    if len(sys.argv)==3:
        train_again(seed,arm,4000)
