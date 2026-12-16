"""P01-Y offline acceptance with no private inputs."""
import numpy as np
import pytest
from research import p01y as y


def test_sparse_and_mirror():
    d = -np.ones((2,15))
    d[:,6] = 20
    d[1] *= -1
    target = np.array([1,0])
    for k,n in zip(y.K,[1,91,1001,3003,1]):
        assert (y.counts(d,target,k)==n).all()
        assert n/len(y.SETS[k])==pytest.approx(k/15)
    result = y.deletion(d,target)
    assert np.allclose(result["flip"],1/15)
    assert result["any"].all() and result["harm"].all()
    assert not result["trim"].any() and not result["help"].any()
    assert np.allclose(y.coverage(d,target,1)["A"],100/15)


def test_ties_repeat_permutation():
    d = np.array([0.,0.,-3.,1.])[:,None]*np.ones((1,15))
    target = np.array([1,0,0,1])
    for k in y.K:
        np.testing.assert_array_equal(y.counts(d,target,k),[0]+[len(y.SETS[k])]*3)
    assert not y.deletion(d,target)["any"].any()
    rng = np.random.default_rng(137)
    d = rng.normal(size=(4,15))
    perm = d[:,rng.permutation(15)]
    np.testing.assert_allclose(d.mean(1),perm.mean(1))
    for k in y.K:
        np.testing.assert_array_equal(y.counts(d,target,k),y.counts(perm,target,k))


def test_fit_affine_and_center():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(32,200))
    a[:,0] = 0
    b = a*2+3
    labels = np.arange(32)%2
    head = y.Head(a,labels)
    assert head.zeros==1
    parts = rng.normal(size=(8,15,200))
    z = parts.mean(1)
    scores = y.p.ridge(a,z,np.eye(2)[labels])
    np.testing.assert_allclose(head(z),scores[:,1]-scores[:,0],atol=1e-12)
    np.testing.assert_allclose(head(z),head(parts).mean(1),atol=1e-12)
    assert np.ptp(head(z,b.mean(0))-head(z))<1e-11
    before = head(z)
    z[0] = 1e6
    np.testing.assert_allclose(head(z)[1:],before[1:])


def test_class_correlation_and_pairing():
    rng = np.random.default_rng(3)
    d = rng.normal(size=(2,8,4,15))
    ix = rng.integers(8,size=8)
    v = next(y.correlations(d,np.bincount(ix,minlength=8)[None]/8))
    for i,a in enumerate(d):
        corr = np.corrcoef(a[ix].reshape(-1,15).T)
        np.testing.assert_allclose(v[i,0],[np.diag(corr,1).mean(),14,
            corr[np.triu_indices(15,10)].mean(),15])
    w = rng.normal(size=(2,3,20,13))
    row = y.summarize("eyes","test",w)
    ref = y.p.summary(w[1]-w[0])
    for k in ref:
        assert row[k]==pytest.approx(ref[k])


def test_person_balance_and_paths():
    rng = np.random.default_rng(8)
    label = np.tile(np.repeat([0,1],4),8)
    a = rng.normal(size=(64,15,200))
    forms = dict(P=a,S=a[:,7],M=a.mean(1).astype("f4").astype(float),J=a[:,1])
    t = np.arange(64)>=32
    heads = {h:y.Head(forms[h][~t],label[~t]) for h in "SMJ"}
    raw = {k:heads[k[0]](forms[k[1]][t]) for k in y.OLD}
    v,_ = y.analyze(forms,heads,raw,t,label[t],4)
    z = {k:np.stack([a,a]) for k,a in v.items()}
    y.derive(z)
    np.testing.assert_allclose(z["D"],z["C_avg"]+z["L_avg"]+z["F_avg"],atol=1e-10)
    forms["M"][t] += 1
    with pytest.raises(ValueError,match="roundoff"):
        y.analyze(forms,heads,{**raw,"MM":raw["MM"]+1000},t,label[t],4)
