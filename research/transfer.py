"""Paired frozen-probe evaluation. Inputs must be audited independent label units."""
import numpy as np
from research.train import PLAN

EVAL = PLAN["eval"]


def draw(y, seed, count):
    rng = np.random.default_rng(seed)
    pools = [rng.permutation(np.flatnonzero(y == c)) for c in np.unique(y)]
    if count == "all":
        return np.concatenate(pools)
    if min(map(len,pools)) < count:
        return None
    return np.concatenate([pool[:count] for pool in pools])


def ridge(train, test, target):
    mean = train.mean(0)
    std = train.std(0)
    std = np.where(std > 0, std, 1.)
    x, z = (train-mean)/std, (test-mean)/std
    offset = target.mean(0)
    y = target-offset
    if len(x) < x.shape[1]:
        return (z@x.T)@np.linalg.solve(x@x.T+np.eye(len(x)),y)+offset
    return z@np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y)+offset


def scores(features, labels, people, fit, count=16):
    x = np.asarray(features, dtype=np.float64)
    fit = np.asarray(fit, dtype=bool)
    people = np.asarray(people)
    classes,y = np.unique(labels,return_inverse=True)
    if len(classes)<2 or len(np.unique(y[fit]))!=len(classes):
        raise ValueError("missing class")
    if np.intersect1d(people[fit], people[~fit]).size:
        raise ValueError("subject leakage")
    if not np.isfinite(x).all() or x.ndim!=2:
        raise ValueError("features")
    truth = y[~fit]
    ids = np.unique(people[~fit])
    groups = [people[~fit]==i for i in ids]
    complete = [g for g in groups if np.unique(truth[g]).size==len(classes)]
    if not complete:
        raise ValueError("no complete subject")
    rows = []
    seeds = EVAL["label_draw_seeds"]
    for seed in seeds[:1] if count=="all" else seeds:
        idx = draw(y[fit],seed,count)
        if idx is None:
            return None
        train = np.flatnonzero(fit)[idx]
        pred = ridge(x[train],x[~fit],np.eye(len(classes))[y[train]]).argmax(1)
        correct = 100.*(truth==pred)
        rows.append([np.mean([correct[g & (truth==c)].mean() for c in range(len(classes))])
                     for g in complete+[np.ones(len(truth),bool)]])
    # The all-label fit is invariant to permutation of training rows.
    values = np.asarray(rows*len(seeds) if count=="all" else rows)
    return dict(by_person=values[:,:-1],pool=values[:,-1],missing=len(groups)-len(complete))


def interval(delta, confidence=.975):
    # Input in pp, same split and order for every seed and draw.
    if delta.ndim != 3 or not np.isfinite(delta).all() or delta.shape[-1] < 2:
        raise ValueError("expected [seed, draw, person]")
    per_person = delta.mean((0,1))
    rng = np.random.default_rng(EVAL["bootstrap_seed"])
    means = np.array([rng.choice(per_person,len(per_person)).mean()
                      for _ in range(EVAL["bootstrap_repeats"])])
    tail = (1-confidence)/2
    return dict(mean=per_person.mean(), seeds=delta.mean((1,2)),
                draws=delta.mean((0,2)), ci=np.quantile(means,[tail,1-tail]))


def quotas(groups, mode, seed):
    """H4 crossed block randomization, only for jointly feasible balanced windows."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    n = len(groups)//3
    if not n or n%15 or not np.array_equal(np.unique(groups,return_counts=True)[1],[n]*3):
        raise ValueError("need equal multiples of 15")
    scale = np.full(len(groups),-1)
    for i in range(3):
        counts = np.full(3,n//3)
        if mode in ("prior","permuted"):
            counts[:] = n//5
            counts[(i+int(mode=="permuted"))%3] = 3*n//5
        elif mode!="uniform":
            raise ValueError(mode)
        scale[rng.permutation(np.flatnonzero(groups==i))] = np.repeat(np.arange(3),counts)
    return scale
