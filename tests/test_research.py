import copy
import math

import numpy as np
import pytest
import torch
from research.objectives import extra, moments, paired, supply
from research.train import EEGJEPA, schedule, update


def test_capacity_reference():
    torch.manual_seed(10)
    x, y = torch.randn(2, 35, 6, dtype=torch.double)
    a, b = x.numpy(), y.numpy()
    u, v = a-a.mean(0), b-b.mean(0)
    s, t, c = u.T@u/35, v.T@v/35, u.T@v/35
    eye = np.eye(6)
    ridge = lambda m: m + .001*np.trace(m)/6*eye
    k2 = np.linalg.solve(ridge(t), c.T @ np.linalg.solve(ridge(s), c))
    ref = lambda m: np.linalg.slogdet(eye+9*m)[1]/(6*math.log(10))
    loss, out = supply(x.requires_grad_(), y.requires_grad_())
    assert out["transfer"] == pytest.approx(ref(k2))
    assert out["exc_h"] == pytest.approx(ref(s/np.mean(a*a)))
    assert out["active"]
    loss.backward()
    assert x.grad.norm() > 0 and y.grad is None
    assert torch.autograd.gradcheck(lambda z: supply(z,y)[0], (x,), fast_mode=True)
    order = torch.randperm(len(x))
    rot = torch.linalg.qr(torch.randn(6,6,dtype=x.dtype)).Q
    torch.testing.assert_close(loss, supply(3*x[order]@rot,y[order])[0])
    assert abs(out["transfer"] - supply(x,y[order])[1]["transfer"]) > 1e-5
    z = x.detach().clone().requires_grad_()
    off, metrics = supply(z,z.detach())
    assert not metrics["active"]
    off.backward()
    assert not z.grad.any()


@pytest.mark.parametrize("n", [2, 10, 500])
def test_degenerate(n):
    torch.manual_seed(90)
    x = torch.randn(n,5)
    for h in (torch.ones_like(x), 1+1e-5*x, x[:,:1].expand_as(x), x):
        loss, stats = supply(h,x)
        assert torch.isfinite(loss) and np.isfinite(list(stats.values())).all()
    if n == 500:
        assert moments(x)[2] > .95


def test_missing():
    valid = torch.tensor([[1,0,0],[1,1,1]], dtype=torch.bool)
    x = torch.randn(2,3,5)
    x[~valid] = torch.nan
    a, b = paired(x, x+1, valid, 7, 2)
    torch.testing.assert_close(a+1,b)
    assert (x[0,0] == a).all(1).any()
    for arm in "CD":
        assert torch.isfinite(extra(arm,x,x,valid,7)[0])
        assert extra(arm,x,x,valid & False,7)[1]["skipped"]


def test_upstream_parity():
    torch.manual_seed(7)
    a = EEGJEPA()
    x = torch.randn(1,19,30,200)
    i = torch.randperm(570)[None]
    def run(model, arm, upstream):
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], weight_decay=.05)
        out = update(model,opt,x,i[:,:300],i[:,300:],schedule(1,20),arm,0,42,upstream=upstream)
        assert all(p.grad is None for p in model.target_encoder.parameters())
        return out
    ref = copy.deepcopy(a)
    expected = run(ref,"A",True)
    for arm in "ACD":
        model = copy.deepcopy(a)
        assert run(model,arm,False) == expected
        for p,q in zip(ref.parameters(),model.parameters()):
            assert torch.equal(p,q)
            if p.grad is not None:
                assert torch.equal(p.grad,q.grad)


def test_position_template():
    from research.diagnose import spectrum, controls
    v = torch.eye(10).repeat(8,1,1)
    assert spectrum(v.flatten(0,1))["rank"] == pytest.approx(9.)
    assert spectrum(v[:,3])["degenerate"]
    x = torch.randn(2,19,30,200)
    phase = dict(controls(x))["phase"]
    magnitude = lambda a: torch.fft.rfft(a.flatten(2)).abs()
    torch.testing.assert_close(magnitude(x), magnitude(phase), atol=1e-4, rtol=1e-4)


def test_transfer():
    from research.transfer import draw, interval, quotas, scores
    y = np.tile([0,1],60)
    people = np.arange(120)//10
    fit = people < 8
    assert set(draw(y,1,4)) <= set(draw(y,1,16))
    assert scores(y[:,None],y,people,fit,64) is None
    out = scores(y[:,None],y,people,fit)
    assert (out["by_person"]==100).all()
    with pytest.raises(ValueError):
        scores(y[:,None],y,people,np.arange(120)<81)
    assert (interval(np.ones((3,20,4)))["ci"]==1).all()
    for mode in ("prior","uniform","permuted"):
        groups = np.repeat(np.arange(3),15)
        scale = quotas(groups,mode,7)
        assert (np.bincount(scale)==15).all()
        assert (groups==scale).sum()==dict(prior=27,uniform=15,permuted=9)[mode]


def test_pool(tmp_path):
    from research.pool import Pool
    import hashlib
    import json
    data = tmp_path/"x.npy"
    np.save(data,np.zeros((4,19,30,200),dtype="f4"))
    spec = dict(split="train",format="fixed19-uV-200Hz-30s",audit_sha256="00"*32,
                array=data.name,sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                rows=[["a","r",0],["a","r",6000],["a","s",0],["b","t",0]])
    path = tmp_path/"manifest.json"
    path.write_text(json.dumps(spec))
    pool = Pool(path,0)
    ix,x = pool.sample(7,2)
    assert torch.equal(pool.sample(7,2)[0],ix) and 3 in ix
    assert x.shape==(2,19,30,200)
    spec["rows"][1][2] = 5999
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError,match="overlap"):
        Pool(path,0)


def test_paired_eyes():
    from research.eyes import score
    fit = np.arange(25)<20
    labels = np.tile([0.,1.],25)
    scores = score(labels[:,None],fit)
    assert set(scores)=={"4","16","all"}
    assert scores["16"].shape==(20,5)
    assert (scores["16"]==100).all()
    shuffled = labels.copy()
    shuffled[40:] = 1-shuffled[40:]
    assert not score(shuffled[:,None],fit)["16"].any()


def test_edf_groups(tmp_path):
    from research.edf_pool import candidates, eligible
    for i in range(100):
        subject = f"{i:08}"
        d = tmp_path/"000"/subject/"visit"/"01_tcp_ar"
        d.mkdir(parents=True)
        for k in range(2):
            (d/f"{subject}_{k}.edf").touch()
    paths = list(candidates(tmp_path))
    assert paths and paths==list(candidates(tmp_path))
    assert all(eligible(p.parts[-4]) for p in paths)
    half = len(paths)//2
    assert len(set(p.parts[-4] for p in paths[:half]))==half


def test_mask_prefetch_cursor():
    from research.train import MASK, NMETTargetSupportCollator, mask_stream
    collate = NMETTargetSupportCollator(**MASK)
    for step in (11,12):
        torch.manual_seed(7*10**7+step*10+1)
        _,c,y = collate([torch.zeros(19,30,200)]*2)
        if step==11:
            masks = mask_stream(7,2,10,12,2)
        index,ctx,tgt = next(masks)
        assert index==step and torch.equal(ctx,c[0]) and torch.equal(tgt,y[0])
    with pytest.raises(StopIteration):
        next(masks)


def test_stability_gates():
    from research.smoke import weights,paired
    rows = [{"C":{"ratio":2.},"D":{"ratio":0.}}]*20
    w = weights(rows)
    assert w["C"]["weight"]==.025 and w["D"]["weight"] is None
    with pytest.raises(ValueError):
        weights(rows[:19])
    with pytest.raises(ValueError):
        paired([],rows)


def test_late_gradient():
    from research.late_gradient import measure
    torch.manual_seed(7)
    h = torch.randn(4,30,6,requires_grad=True)
    z = torch.randn_like(h,requires_grad=True)
    metrics = measure(h,z,h.square().mean(),13)
    assert metrics["D"]>0 and metrics["C"]>0
    assert h.grad is None and z.grad is None
    assert np.isfinite(list(metrics.values())).all()


def test_delayed_independent_optimizer():
    from research.delayed import branches
    model = EEGJEPA()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    p = opt.param_groups[0]["params"][0]
    p.grad = torch.ones_like(p)
    opt.step()
    arms = branches(dict(model=model.state_dict(),optimizer=opt.state_dict()),"cpu")
    pointers = []
    for net,optimizer in arms.values():
        q = optimizer.param_groups[0]["params"][0]
        assert torch.equal(q,p)
        pointers.append(optimizer.state[q]["exp_avg"].data_ptr())
    assert len(set(pointers))==3


def test_mixed_allowlist():
    from research.mixed import select,NAMES
    row = dict(path="/files/on004166/sub-x/eeg/run_task-WM_eeg.h5",count=30,
               ids=list(range(19)),source_sha256="a"*64)
    vocab = dict(enumerate(NAMES))
    assert select(row,vocab)[2]==list(range(19))
    assert select(dict(row,count=29),vocab) is None
    assert select(dict(row,path=row['path'].replace("on004166","on004602")),vocab) is None
    assert select(dict(row,ids=row['ids'][:-1]),vocab) is None


def test_mi_event_boundaries(tmp_path):
    from research.imagery import events
    p = tmp_path/"cue.tsv"
    p.write_text("onset\tduration\ttrial_type\tvalue\tsample\n2.001\t4\tleft_hand\t1\t2001\n"
                 "10\t4\tright_hand\t2\t10000\n")
    assert list(events(p,14000))==[(2001,0),(10000,1)]
    assert list(events(p,13999))==[(2001,0)]
    p.write_text(p.read_text().replace("2.001","2.003"))
    with pytest.raises(ValueError):
        list(events(p,14000))


def test_derange():
    from research.positional import derange
    positions = torch.tensor([4,3,5,1,2,2,3,4,4])
    a,b = derange(positions,7)
    assert len(a)==7 and (a!=b).all()
    assert torch.equal(a.sort().values,b.sort().values)
    assert torch.equal(positions[a],positions[b])


def test_screen_calibration():
    from research.screen import calibrate
    rows = [dict(C=dict(ratio=2.),D=dict(active=i>=200,ratio=3. if i>=200 else 0.)) for i in range(400)]
    assert calibrate(rows[:200])["D"]["weight"] is None
    w = calibrate(rows)
    assert w["C"]["start"]==1 and w["D"]["start"]==201
    assert w["D"]["weight"]==.05/3


def test_event_clocks():
    from research.scales import candidates,names
    stages = [dict(offset="0",onset=str(30*i),duration="30",stage=label)
              for i,label in enumerate(["REM","N1","N2"])]
    assert candidates("sleep",stages,90*256)==[[60*256],[0]]
    stages[1]["offset"]="1"
    assert candidates("sleep",stages,90*256)==[[],[]]
    rows = [dict(trial_type=k,value=v,sample=str(i),onset=str(i/1000))
            for k,v,i in [("Target","2",2000),("NonTarget","1",2010),("NonTarget","1",5000)]]
    assert candidates("erp",rows,6000)==[[2000],[5000]]
    assert names(["Fp1-M2","T4-M1","T5-M2"])==["FP1","T8","P7"]


def test_short_encoder_and_features(tmp_path):
    from research.eyes import encode,features
    x = np.random.default_rng(0).normal(size=(2,19,200)).astype("f4")
    assert np.isfinite(dict(features(x))["bands_cov"]).all()
    path = tmp_path/"enc.pt"
    net = EEGJEPA().eval()
    torch.save({"context_encoder."+k:v for k,v in net.context_encoder.state_dict().items()},path)
    assert encode(x,path).shape==(2,200)


def test_report_and_inventory(monkeypatch,tmp_path):
    from research import follow_screen
    import hashlib,subprocess,sys
    base=tmp_path/"screen100/encoders"
    base.mkdir(parents=True)
    (base/"42-A.pt").write_bytes(b"hello")
    (base/"42-B.pt").write_bytes(b"world")
    (tmp_path/"screen100.log").write_text("1.00 verified 42 A\n2.00 verified 42 B\ncomplete\n")
    calls=[]
    run=subprocess.check_output
    def local(cmd,input,timeout):
        calls.append(cmd)
        return run([sys.executable,"-",*cmd[-1].split("python3 - ")[1].split()],
                   cwd=tmp_path,input=input,timeout=timeout)
    monkeypatch.setattr(follow_screen.subprocess,"check_output",local)
    expected={k:hashlib.sha256((base/(k+".pt")).read_bytes()).hexdigest() for k in ("42-A","42-B")}
    assert follow_screen.inventory("config",tmp_path)==(expected,True)
    assert len(calls)==1 and (tmp_path/"42-B.pt").read_bytes()==b"world"
    assert follow_screen.inventory("config",tmp_path)==(expected,True)
    (tmp_path/"42-A.pt").write_bytes(b"changed")
    with pytest.raises(ValueError):
        follow_screen.inventory("config",tmp_path)
    assert len(calls)==3
    row = {k:dict(curve={"16":50.},paired=[[47.,53.]]) for k in follow_screen.TASKS}
    report = follow_screen.render({"42-A":row,"42-C":row},"测试")
    assert "42-C" in report and "47.0" not in report and "[+0.00, +0.00]" in report


def test_equal_width_pools():
    from research.readout import pools
    x = torch.zeros(2,19,4,200)
    x[:,:16:2] += 3
    x[:,:,2:] += 2
    result = pools(x)
    assert all(z.shape==(2,200) for z in result.values())
    assert torch.all(result["sides"]==3) and torch.all(result["time"]==2)
    assert "time" not in pools(x[:,:,:1])


def test_matched_h4():
    from research.h4 import matched, WIDTHS, MODES, support
    for scale in range(3):
        for a in range(30):
            m = support(scale,a,np.random.default_rng(a+scale*30))
            idx = np.flatnonzero(np.diff(np.r_[0,m,0]))
            assert m[a] and m.sum()==13 and sorted(idx[1::2]-idx[::2])==list(WIDTHS[scale])
    groups = np.repeat(np.arange(3),60)
    source = [str(g)+"-"+str(i%2) for i,g in enumerate(groups)]
    plans = list(matched(groups,source,[15]*180,range(180),42))
    for mode in MODES:
        assert np.array_equal(np.bincount([r[mode][0] for r in plans]),[60]*3)
    for row in plans:
        for scale,ctx,tgt in row.values():
            assert len(tgt)==247 and len(set(ctx.tolist()+tgt.tolist()))==570
            assert all((tgt==30*c+15).any() for c in range(19))
            for other,_,t in row.values():
                if scale==other:
                    assert torch.equal(tgt,t)
    with pytest.raises(ValueError):
        list(matched(groups,source,[None]*180,range(180),42))
    with pytest.raises(ValueError):
        list(matched(groups,["one"]*180,[0]*180,range(180),42))


def test_h4_model_step():
    from research.h4 import matched,MODES
    from research.train import update,schedule
    torch.manual_seed(7)
    groups=np.repeat(np.arange(3),60)
    ids=[str(g)+"-"+str(i%2) for i,g in enumerate(groups)]
    it=matched(groups,ids,[15]*180,range(180),42)
    batch=[next(it),next(it)]
    x=torch.randn(2,19,30,200)/10
    model=EEGJEPA()
    for mode in MODES:
        student=copy.deepcopy(model)
        opt=torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],weight_decay=.05)
        c,t=[torch.stack([r[mode][i] for r in batch]) for i in (1,2)]
        log=update(student,opt,x,c,t,schedule(1,20),"A",0,7)
        assert math.isfinite(log["loss"]) and log["grad"]>0


def test_h4_bound():
    from research.h4_inventory import bound,NAMES
    segment = dict(status="ACCEPT",effective_channels=NAMES,output_start=2,output_stop=9002)
    report = dict(binding=dict(plan=dict(source_signature=dict(kind="continuous"))),
                  segments=[segment,segment,dict(segment,status="REJECT"),
                            dict(segment,effective_channels=NAMES[:-1]),
                            dict(segment,pre_record_exclusion_status="ACCEPT")])
    assert bound(report)==2
    report["binding"]["plan"]["source_signature"]["kind"]="epochs"
    assert bound(report)==0


def test_h4_quality():
    from research.h4_quality import quality
    x=np.tile(np.arange(6000,dtype="f4")%100,(19,1))
    assert len(quality(x))==64
    x[0,0]=-100
    assert quality(x)=="peak"
    x[0]=0
    assert quality(x)=="flat"
    x[0,1]=np.nan
    assert quality(x)=="invalid"


def test_screen_stats():
    from research.screen_stats import summary
    rows = [dict(step=i,reg=1,peak=2**30,grad=1,pred=.1,seconds=.5,D={"ratio":int(i>3000)})
            for i in range(1,4001)]
    assert summary(rows,"D",.05).endswith("| 1000 | 0.00 / 0.00 / 5.00 | 5.00")
    with pytest.raises(ValueError):
        summary(rows[1:],"A",0)


def test_signal_entropy_and_probe():
    from research.signal_readout import entropy,probe
    wave=np.random.default_rng(1).normal(size=400)
    y=wave.reshape(-1,4).mean(1)
    a=np.lib.stride_tricks.sliding_window_view(y,3)
    count=[sum(max(abs(row[:m]-prev[:m]))<=.2*y.std() for i,row in enumerate(a)
               for prev in a[:i]) for m in (2,3)]
    assert entropy(wave)==pytest.approx(np.log((count[0]+1)/(count[1]+1)))
    x=np.arange(30,dtype=float)[:,None]
    assert probe(x,np.arange(30)%2==0,x)>.97


def test_paired_r2():
    from research.half_control import compare
    y=np.random.default_rng(7).normal(size=(32,3))
    a,b,d,lo,hi=compare(y,y,y+1,4)
    assert a==pytest.approx(1) and b<1 and d==pytest.approx(a-b)
    assert 0<lo<hi
    assert compare(y,y,y,4)==pytest.approx((1,1,0,0,0))


def test_development_gate():
    from research.screen_decision import assess
    def fake(v):
        return {t:{"paired":[[v]*n]*20,"curve":{"16":v}}
                for t,n in dict(eyes=13,mi=12,erp=4,sleep=16,mi_pre=12,erp_pre=4).items()}
    data={"42-A":fake(50),"42-C":fake(53)}
    assert "已配对 1/3" in assess(data)
    for s in ("137","3072"):
        data[s+"-A"]=fake(50)
        data[s+"-C"]=fake(50)
    assert "达到数值门槛" in assess(data)
    data["42-C"]["mi"]=fake(52)["mi"]
    assert "未达到两族" in assess(data)
    del data["42-A"]
    with pytest.raises(ValueError):
        assess(data)


def test_h4_offset_controls():
    from research.h4_offsets import variants
    x=np.random.default_rng(9).normal(size=(19,6000))+200
    raw,dc,car,bp,combined=variants(x)
    np.testing.assert_array_equal(raw,x)
    np.testing.assert_allclose(dc.mean(1),0,atol=1e-10)
    for a in [car,combined]:
        np.testing.assert_allclose(a.mean(0),0,atol=1e-10)
    assert np.abs(bp).max()<100
