"""Matched H4 full-grid support. One window is fixed19 x 30 one-second patches."""
import hashlib

import numpy as np
import torch

from research.transfer import quotas

MODES = ("uniform","prior","permuted")
# Total 13 hidden seconds per electrode, 43.33% of 570 tokens.
WIDTHS = ((1,)*13,(2,3,4,4),(6,7))


def support(scale,anchor,rng):
    """Sample a separated composition, conditional on covering the shared anchor."""
    if scale not in range(3) or anchor not in range(30):
        raise ValueError("unknown scale or out-of-window cue")
    widths = WIDTHS[scale]
    n = len(widths)
    for _ in range(256):
        order = rng.permutation(widths)
        # Draw n bars, giving n+1 gaps and one guaranteed blank between runs.
        bars = np.sort(rng.choice(18,n,replace=False))
        gaps = np.diff(np.r_[-1,bars,18])-1
        gaps[1:-1] += 1
        starts = np.cumsum(gaps[:-1])+np.r_[0,np.cumsum(order[:-1])]
        mask = np.zeros(30,dtype=bool)
        for start,size in zip(starts,order):
            mask[start:start+size] = True
        if mask[anchor]:
            return mask
    raise RuntimeError("no feasible support found")


def matched(groups,source,anchors,keys,seed):
    """Require a pre-audited balanced block; never infer task membership or event clocks."""
    groups = np.asarray(groups)
    if set(groups.tolist())!={0,1,2}:
        raise ValueError("three paradigm groups required")
    if not len(source)==len(anchors)==len(keys)==len(groups)==len(set(keys)):
        raise ValueError("unaligned or duplicate windows")
    if any(type(a) not in (int,np.int64,np.int32) or a not in range(30) for a in anchors):
        raise ValueError("invalid anchor")
    if any(len({s for s,g in zip(source,groups) if g==i})<2 for i in range(3)):
        raise ValueError("multiple sources required within each group")
    plans = {mode:quotas(groups,mode,seed) for mode in MODES}
    for plan in plans.values():
        for s in set(source):
            if set(plan[np.asarray(source)==s])!={0,1,2}:
                raise ValueError("rebuild common block for source crossover")
    for i,(anchor,key) in enumerate(zip(anchors,keys)):
        cache = {}
        result = {}
        for mode,plan in plans.items():
            scale = int(plan[i])
            if scale not in cache:
                token = hashlib.sha256(f"{seed}/{key}/{scale}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(token[:8],"big"))
                mask = np.stack([support(scale,anchor,rng) for _ in range(19)]).ravel()
                ctx = torch.from_numpy(rng.permutation(np.flatnonzero(~mask)))
                tgt = torch.from_numpy(rng.permutation(np.flatnonzero(mask)))
                cache[scale] = (ctx,tgt)
            result[mode] = (scale,*cache[scale])
        yield result
