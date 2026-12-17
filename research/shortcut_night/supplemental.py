"""Independent fixed-reference RMS extension if the original hardware remains occupied."""
from night import *
from fixed import Fixed
from standby import inputs, state
from replay_masks import checksum
from resume_host import exact_zero

def fit(seed,arm,stop,smoke):
    import os
    start = time.time()
    if smoke:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.cuda.set_per_process_memory_fraction(.85)
    pack,pool = inputs()
    meta = json.loads(Path(f'portable/{seed}.json').read_text())
    cache_sha = json.loads(Path('portable/masks.json').read_text())[str(seed)]
    assert checksum(seed)==cache_sha
    net = EEGJEPA().cuda().train()
    initial,source = state(f'{seed}-A-0')
    net.load_state_dict(initial)
    assert fingerprint(*net.state_dict().values())==meta['init']
    assert arm in ('Fixed','Anew')
    model = Fixed(net,arm) if arm=='Fixed' else Treatment(net,'A')
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],weight_decay=.05)
    out = Path('smoke' if smoke else 'standby')/f'{seed}-{arm}'
    out.mkdir(exist_ok=True,parents=True)
    cfg = dict(seed=seed,arm=arm,source=source,pool=pool.digest,masks=cache_sha,code=sha(__file__),
               fixed=sha('fixed.py'),panel=sha('panel.pt'),runtime=str(torch.__version__))
    cursor = max([i for i in STEPS if (out/f'step-{i}.pt').exists()]+[0])
    if cursor>=stop:
        return
    if cursor:
        saved = torch.load(out/f'step-{cursor}.pt',map_location='cpu',weights_only=False)
        assert saved['cfg']==cfg and saved['step']==cursor
        net.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        del saved
    if not smoke:
        assert json.loads((Path('smoke')/f'{seed}-{arm}/done.json').read_text())['cfg']==cfg
    hx = pool.sample(20261217,128)[1].cuda()/100
    anchor = EEGJEPA().cuda()
    path = out/'trace.jsonl'
    if path.exists():
        rows = path.read_bytes().splitlines(True)[:cursor]
        assert len(rows)==cursor
        path.rename(out/f'previous-{time.time_ns()}')
        path.write_bytes(b''.join(rows))
    with path.open('a') as f:
        for i in range(cursor+1,stop+1):
            tick = time.time()
            stream = seed*10**7+i*10
            ix,x = pool.sample(stream,128)
            old,c,t = batch(seed,i,'A')
            fp = fingerprint(ix,c,t)
            assert fp==meta['trace'][i-1]['batch']
            if i==3 and smoke:
                hook = net.context_encoder.patch_embedding.register_forward_pre_hook(exact_zero)
                torch.use_deterministic_algorithms(True)
            def step():
                return update(model,opt,x.cuda()/100,c,t,schedule(i,4000),'A',0,stream+2,True)
            try:
                log = step()
            except Exception:
                atomic(out/'failure.json',dict(step=i,**cfg))
                raise
            if i==2 and smoke:
                torch.save((net.state_dict(),opt.state_dict()),out/'restore.pt')
            if i==3 and smoke:
                before = {k:v.clone() for k,v in net.state_dict().items()}
                weights,optim = torch.load(out/'restore.pt',map_location='cpu',weights_only=False)
                net.load_state_dict(weights)
                opt.load_state_dict(optim)
                if arm=='Fixed':
                    model.counter = 2
                check = step()
                hook.remove()
                torch.use_deterministic_algorithms(False)
                log['resume_max'] = max((before[k]-v).abs().max().item() for k,v in net.state_dict().items())
                assert log['resume_max']<1e-5 and abs(check['loss']-log['loss'])<1e-5
                (out/'restore.pt').unlink()
            w = compute_min_distances(c,t,30).float().rsqrt().mean().item()
            log.update(step=i,batch=fp,delete=0.,rms=model.rms.tolist(),weights=[w,w],
                       seconds=time.time()-tick,peak=torch.cuda.max_memory_allocated())
            if arm=='Anew':
                log['diff'] = abs(log['loss']-meta['trace'][i-1]['loss'])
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
                    raise RuntimeError('health review')
            if i%100==0:
                print(i,log['loss'],time.time()-start,flush=True)
    atomic(out/'done.json',dict(cfg=cfg,trace=sha(path),seconds=time.time()-start,step=stop))

if __name__=='__main__':
    seed,arm = int(sys.argv[1]),sys.argv[2]
    fit(seed,arm,20,True)
    fit(seed,arm,4000,False)
