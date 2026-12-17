import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from research import ns01 as n
from research.ns01_data import match
from research.ns01_event import plans,swaps,fixed


def test_minimum_matching():
    a = [dict(i=i,dt=2.) for i in range(7)]
    b = [dict(i=i,dt=2.) for i in range(3,10)]
    assert not match(a,b[:3])
    for aa,bb in [(a,b),(a[:4],b),(a,b[:4]),(a[:4],b[:4])]:
        pairs = match(aa,bb)
        assert len(pairs)==len({u['i'] for u,v in pairs})==len({v['i'] for u,v in pairs})==4
    assert all(u==v for u,v in match(a,b))


def test_regularization():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(64,37))
    x[:,1]=1
    t = np.arange(64)>=32
    a = n.kernel(x,np.arange(32),t)
    y = np.eye(2)[np.arange(32)%2]
    assert a[0].trace()==pytest.approx(32.)
    for k,alpha in [(a,1),((a[0]*0,a[1]*0),2),((np.eye(32),a[1]*0),3)]:
        np.testing.assert_allclose(n.solve(n.mix(a,k),y),n.solve(a,y,alpha),atol=1e-10)
    with pytest.raises(ValueError):
        n.kernel(x*0,np.arange(32),t)
    x[t] += 500
    np.testing.assert_array_equal(a[0],n.kernel(x,np.arange(32),t)[0])


def test_swap_and_nesting():
    fit = np.arange(51)<32
    d = plans(fit)
    np.testing.assert_array_equal(d["4"],d["16"][:,:8])
    np.testing.assert_array_equal(d["16"],d["64"].reshape(20,16,8)[:,:,:2].reshape(20,-1))
    for z in d.values():
        assert fit[z//16].all()
        assert (z[:,::2]+1==z[:,1::2]).all()
        for i in z:
            assert len(set(i))==len(i)
    s = swaps(16*len(fit))
    assert (s[::2]+s[1::2]==1).all()
    assert not np.array_equal(s[0],s[-2])


def test_permutation_refit():
    x = np.random.default_rng(3072).normal(size=(64,7))
    t = np.arange(64)>=32
    ids = np.arange(32)[None]
    perm = swaps(64)[:,:12]
    _,null = fixed(x,ids,t,np.arange(64)%2,perm=perm)
    for j in range(len(null)):
        y = perm[:,j]
        pred = n.predict(n.kernel(x,ids[0],t),y[ids[0]])
        assert null[j]==pytest.approx((pred==y[t]).mean()*100)


def test_reference():
    from research.ns01_words import car
    rng = np.random.default_rng(123)
    v = rng.normal(size=(2,19,200))
    ref = rng.normal(size=(2,1,200))
    np.testing.assert_allclose(car(v),car(v+ref),atol=1e-6)
    np.testing.assert_allclose(car(v).mean(1),0,atol=1e-6)
