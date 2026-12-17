"""Numerical gates for the actual historical model, full batch paths and controls."""
from night import *
from models.eeg_jepa import compute_structured_latent_loss
from cache import graph, priority, sparse

@torch.no_grad()
def verify():
    start = time.time()
    net = EEGJEPA().cuda().eval()
    load(net,42,'A',4000)
    out = {}
    for seed in SPEC['seeds']:
        rates = []
        for i in range(1,33):
            o,c,t = batch(seed,i,'G','cpu')
            _,q,_ = batch(seed,i,'Q','cpu')
            assert c.shape==q.shape and hidden(c).sum()==(570-c.size(1))*128
            assert np.isfinite(priority(o.numpy(),sparse(graph().min(0)))).sum(1).min()>=o.size(1)-c.size(1)
            rates.append(1-c.size(1)/o.size(1))
        out[str(seed)] = np.mean(rates)
        assert np.mean(rates)>.05
    x = Pool(POOL,100).sample(20261217,8)[1].cuda()/100
    o,c,t = [v[:8] for v in batch(42,1,'G')]
    assert torch.equal(hidden(o),binary(t,len(o),19,30))
    toy = torch.zeros_like(x)
    toy[:,7,11,23] = 1
    assert (pick(toy.flatten(1,2),torch.full_like(t[:,:1],221))[:,:,23]==1).all()
    assert (binary(torch.full_like(t[:,:1],221),8,19,30)[:,7,11]==1).all()
    for bf in [False,True]:
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf):
            raw = net(x,o,t,hidden(o))
            split = Treatment(net,'A')(x,o,t,None,True)[0]
            delta = max((a.float()-b.float()).abs().max().item() for aa,bb in zip(raw,split) for a,b in zip(aa,bb))
            out['split'+str(bf)] = delta
            assert delta<1e-5
            for v in [c,o]:
                pred = student(net,x,v,t)[1]
                for d in (x,x.roll(1,0)):
                    mix = torch.where(hidden(v).bool()[...,None],d,x)
                    p = student(net,mix,v,t)[1]
                    assert all(torch.equal(a,b) for a,b in zip(pred,p))
        raw = [[v.float() for v in layer] for layer in raw]
        _,pred,context,stats = compute_structured_latent_loss(*raw,o,t,30,PLAN['context_weight'],return_stats=True)
        err = abs(np.mean([F.smooth_l1_loss(p,h).item() for p,h in zip(raw[1],raw[3])])-pred)
        out['pred'+str(bf)] = err
        assert err<1e-5
        mask = torch.ones_like(t,dtype=torch.bool)
        mask[:,-1] = False
        def masked():
            return compute_structured_latent_loss(*raw,o,t,30,0,tgt_valid_mask=mask)[1]
        first = masked()
        raw[1][0][:,-1] += 100
        assert first==masked()
    h = teacher(net,x)
    old = fingerprint(*h)
    student(net,x.roll(1,0),o,t)
    assert old==fingerprint(*h)
    y = residual(h[0]).unflatten(1,(19,30))
    assert not y.requires_grad
    out['margin'] = max(y.mean(d).abs().max().item() for d in ((0,1),(0,2)))
    assert out['margin']<1e-5
    assert erank(torch.ones(16,8))==0
    pos = torch.eye(8)[None].repeat(8,1,1)
    sig = torch.eye(8)[:,None].repeat(1,8,1)
    for v,stationary in ((pos,True),(sig,False)):
        assert bool(F.smooth_l1_loss(v,v.mean(0).expand_as(v))==0)==stationary
        assert bool(F.smooth_l1_loss(v,v.roll(1,0))==0)==stationary
    out.update(seconds=time.time()-start,code=sha(__file__),input=sha(checkpoint(42,'A',4000)))
    print(out)
    atomic('verified.json',out)

if __name__=='__main__':
    verify()
