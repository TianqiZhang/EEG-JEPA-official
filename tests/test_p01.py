"""Synthetic acceptance tests for P01, independent of all EEG files."""
import numpy as np
import pytest
import torch

from research.p01 import designs, score, summary, regression
from research.readout import pools
from research.transfer import ridge, scores
from research.eyes import score as eye_score


def solve(x,z,y,alpha):
    g,c = x@x.T,z@x.T
    return g,c,c@np.linalg.solve(g+alpha*np.eye(len(g)),y-y.mean(0))+y.mean(0)


def orthogonal(x):
    f = np.fft.rfft(x,norm="ortho")
    return np.column_stack((f[:,0].real,f[:,-1].real,
                            f[:,1:-1].real*np.sqrt(2),f[:,1:-1].imag*np.sqrt(2)))


def standard(x,z):
    sd = x.std(0)
    d = int((sd>0).sum())
    if not d:
        raise ValueError("zero trace")
    return (x-x.mean(0))/np.where(sd>0,sd,1.),(z-x.mean(0))/np.where(sd>0,sd,1.),d


def test_fourier_and_kernel():
    rng = np.random.default_rng(9000)
    a = rng.normal(size=(48,200))
    y = rng.normal(size=(32,2))
    a = (a-a[:32].mean(0))/a[:32].std()
    b = orthogonal(a)
    raw = solve(a[:32],a[32:],y,1)
    freq = solve(b[:32],b[32:],y,1)
    for x,z in zip(raw,freq):
        np.testing.assert_allclose(x,z,atol=1e-9,rtol=1e-9)
    counter = np.max(abs(ridge(a[:32],a[32:],y)-ridge(b[:32],b[32:],y)))
    assert counter>1e-3
    a[:32,0] = 2
    x,z,d = standard(a[:32],a[32:])
    assert d==199 and np.all(x[:,0]==0) and np.any(z[:,0]!=0)
    g,c,_ = solve(x,z,y,1)
    assert np.trace(g)/len(g)==pytest.approx(d)
    pred = (c/d)@np.linalg.solve(g/d+np.eye(len(g))/d,y-y.mean(0))+y.mean(0)
    ref = ridge(a[:32],a[32:],y)
    np.testing.assert_allclose(pred,ref,atol=1e-9,rtol=1e-9)
    changed = a[32:].copy()
    changed[:,0] = 100
    np.testing.assert_allclose(ridge(a[:32],changed,y),ref,atol=1e-9,rtol=1e-9)
    np.testing.assert_allclose(ridge(a[:32],changed[:1],y),ref[:1],atol=1e-9,rtol=1e-9)
    with pytest.raises(ValueError):
        standard(np.ones((5,2)),np.eye(2))
    print("max errors: train, cross, pred, counterexample, normalized",
          *[np.max(abs(u-v)) for u,v in zip(raw,freq)],counter,np.max(abs(pred-ref)))


def test_paired_layouts():
    fit = np.arange(48)%3!=2
    plans = designs("sleep",fit)
    rng = np.random.default_rng(9)
    x = rng.normal(size=(384,11))
    ids = np.repeat(np.arange(48),8)
    y = np.tile(np.repeat([0,1],4),48)
    for b in (4,16,64,"all"):
        expected = scores(x,y,ids,fit[ids],b)["by_person"]
        obs = score(x,fit,4,plans[str(b)])
        np.testing.assert_array_equal(obs,expected[:len(obs)])
    for j in range(20):
        for lo,hi in (("4","16"),("16","64")):
            assert set(plans[lo][j])<=set(plans[hi][j])
        for a,b in ((4,8),(8,16)):
            u = plans[f"D{a}"][j].reshape(a,2,-1)
            v = plans[f"D{b}"][j].reshape(b,2,-1)
            assert np.all(u//8==u[:,0:1,0:1]//8)
            assert np.all((u//4)%2==np.arange(2)[None,:,None])
            np.testing.assert_array_equal(u[:,:,:16//b],v[:a])
    with pytest.raises(ValueError):
        score(x,fit,4,np.array([[16]]))
    eye = designs("eyes",fit)
    np.testing.assert_array_equal(score(x[:96],fit,1,eye["16"]),eye_score(x[:96],fit)["16"])


def test_layout_and_resampling():
    x = torch.arange(570,dtype=torch.float64)[None,:,None].expand(1,570,200)
    vals = pools(x)
    assert (vals["time"]==15).all() and (vals["sides"]==-30).all()
    assert "time" not in pools(x[:,:19])
    alt = pools(x[:,torch.randperm(570)])
    for k in ("mean","std"):
        torch.testing.assert_close(alt[k],vals[k])
    a = np.random.default_rng(1).normal(size=(3,5,8))
    for k in ("delta","low","high","drop_person_min","drop_person_max"):
        assert summary(a)[k]==pytest.approx(summary(a.repeat(3,1))[k])


def test_common_mask():
    y = np.column_stack([np.arange(16.),np.ones(16)])
    pred = np.stack([y,y+1])[:,None]
    s,mask = regression(y,pred,2)
    assert np.all(mask==1)
    np.testing.assert_allclose(s[0],1.)
    assert s[1,0,0]==pytest.approx(1-1/y[:,0].var())
    assert s[1,0,-1]==pytest.approx(1-1/y[:-2,0].var())
    with pytest.raises(ValueError):
        regression(y[:,1:],pred[:,:,:,1:],2)
