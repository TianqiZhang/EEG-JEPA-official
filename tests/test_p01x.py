"""P01-X acceptance using only synthetic data."""
import hashlib

import numpy as np
import pytest
import torch

from research import p01x as x
from research import p01x_lemon as l


def test_clock_and_half_open():
    # First marker just beyond an output tick, last just short.
    assert l.bounds(1,125001,[(0,20000)]) == (0,2000,7999)
    assert l.bounds(0,100000,[(1000,7000)]) == (0,1000,6000)
    assert l.bounds(0,100000,[(1000,6999),(6999,7000)]) is None
    assert l.bounds(0,300000,[(12000,18001),(2000,8001)]) == (1,2000,6001)
    assert l.bounds(0,300000,[(12000,18002),(2000,8001)]) == (0,12001,6002)


def test_hash_pair_and_gate():
    assert l.split_key("demo")[0]==hashlib.sha256(b"p01x-v1/split/demo").hexdigest()
    assert l.choose("demo",0,{1,3,5,8}) is None
    for rank in range(4):
        order = l.order("demo",rank)
        assert sorted(order)==list(range(1,16))
        valid = [i for i in range(1,16) if (i>8)==(rank>=2) and (i-1)%2==rank%2]
        assert order[0]==min(valid,key=lambda i:hashlib.sha256(f"p01x-v1/pair/demo/{i}".encode()).digest())
        assert l.choose("demo",rank,{15,16})==15
    for n,m in [(15,41),(16,39),(16,40),(143,72)]:
        assert l.eligible(np.arange(n+m)<n)==(n>=16 and m>=40)
    w = np.tile(np.arange(6000)%99,(19,1)).astype(float)
    assert l.quality(w)=="pass"
    for value,status in [(100,"peak"),(-100,"peak"),(0,"flat"),(np.nan,"nonfinite")]:
        w[0] = value
        assert l.quality(w)==status


def test_marker_conversion(tmp_path):
    path = tmp_path/"a_eeg.vhdr"
    rows = ["onset\tsample\ttrial_type\tvalue"]
    marks = []
    for i in range(480):
        code = 3 if i//30%2==0 else 2
        rows.append(f"{2*i}\t{5000*i}\tStimulus/S{210 if code==3 else 200}\t{code}")
        marks.append(f"Mk{i}=Stimulus,S {code},{5000*i+1},1,0")
    (tmp_path/"a_events.tsv").write_text("\n".join(rows))
    path.with_suffix(".vmrk").write_text("\n".join(marks))
    assert len(l.markers(path,{}))==16
    marks[0] = marks[0].replace("S 3","S 4")
    path.with_suffix(".vmrk").write_text("\n".join(marks))
    with pytest.raises(ValueError):
        l.markers(path,{})


def test_segments_and_joint():
    def fake(a):
        return [a.flatten(1,2)]
    w = torch.arange(2*19*6000,dtype=torch.float32).reshape(2,19,6000)
    parts,r = x.arms(w)
    assert parts.shape==(2,15,19,400)
    for i in range(15):
        assert torch.equal(r[:,:,400*i:400*(i+1)],w[:,:,2800:3200])
    j = x.encode(fake,w.numpy(),True)
    m = x.encode(fake,w.numpy(),False)
    assert all(v.shape==(2,200) for v in [*j.values(),*m.values()])
    expected = (w[:,:,2800:3200].reshape(2,19,2,200)/100).mean((1,2))
    torch.testing.assert_close(torch.from_numpy(j["J8"]),expected)
    torch.testing.assert_close(torch.from_numpy(m["P7"]),expected)
    rev = parts.flip(1).transpose(1,2).reshape_as(w)
    np.testing.assert_allclose(m["M"],x.encode(fake,rev.numpy(),False)["M"],rtol=1e-6)


def test_frozen_cross_and_trace():
    rng = np.random.default_rng(18)
    fit = np.arange(12)<8
    ids = x.p.designs("eyes",fit)["4"][:1]
    a,b = rng.normal(size=(2,24,20))
    b += 40
    y = np.eye(2)[np.arange(24)%2]
    train = a[ids[0]]
    target = y[ids[0]]
    test = b[16:]
    offset = train.mean(0)
    u,v = [(t-offset)/train.std(0) for t in (train,test)]
    expected = v@np.linalg.solve(u.T@u+np.eye(20),u.T@(target-.5))+.5
    np.testing.assert_allclose(x.kernel(train,test,target,1/20),expected,atol=1e-10)
    scores = x.probe(a,fit,1,ids,b)
    np.testing.assert_array_equal(scores[0],(expected.argmax(1)==np.arange(8)%2).reshape(4,2).mean(1)*100)
    b[:16] = np.nan
    b[-1] = 1e6
    assert np.array_equal(x.probe(a,fit,1,ids,b)[:,:-1],scores[:,:-1])
    with pytest.raises(ValueError):
        x.kernel(train*0,test,target)
    with pytest.raises(ValueError):
        x.probe(a,fit,1,np.array([[16,17]]),b)


def test_statistics():
    w = np.random.default_rng(7).normal(size=(19,6000))+np.repeat(np.arange(15),400)
    s,m,c,avg,whole = x.stats(w)
    assert s.shape==m.shape==(95,)
    ix = np.triu_indices(19)
    np.testing.assert_allclose(c,np.cov(w[:,2800:3200])[ix],atol=1e-12)
    np.testing.assert_allclose(avg,np.mean([np.cov(a)[ix] for a in np.split(w,15,1)],0),atol=1e-12)
    assert not np.allclose(avg,whole)


def test_difference_and_bootstrap():
    a,b,c = np.random.default_rng(8).normal(size=(3,2,3,20,13))
    np.testing.assert_allclose((a-b)+(b-c),a-c,atol=1e-12)
    delta = np.diff(a-b,axis=0)[0]
    v = x.p.summary(delta)
    rng = np.random.default_rng(9000)
    samples = delta.mean((0,1))[rng.integers(13,size=(5000,13))].mean(1)
    np.testing.assert_allclose([v["low"],v["high"]],np.quantile(samples,[.025,.975]))


def test_score_stops_before_features(tmp_path):
    import json
    from research.p01x_score import score
    out = tmp_path/"x1"
    out.mkdir()
    raw = json.dumps({"logs":[dict(selected=1,fit=i<47) for i in range(63)]}).encode()
    digest = x.sha(raw)
    (out/f"{digest}.json").write_bytes(raw)
    with pytest.raises(ValueError,match="below gate"):
        score(tmp_path,digest)
    assert not list(out.glob("*.npz"))
