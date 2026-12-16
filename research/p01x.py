"""P01-X paired development probes. Private output only."""
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from research import p01 as p
from research.p01 import check, sha


def freeze(root, name, manifest):
    out = root / name
    check(not out.resolve().is_relative_to(p.HERE.parent), "private output")
    out.mkdir(exist_ok=True, mode=0o700)
    manifest["code"] = {f.name: sha(f.read_bytes()) for f in p.HERE.glob("p01x*.py")}
    buf = json.dumps(manifest, sort_keys=True).encode()
    path = out / (sha(buf) + ".json")
    path.write_bytes(buf)
    print("freeze", name, path.stem, manifest["code"], flush=True)
    return out


def students(root, out):
    shutil.copyfile(root/"p01/init.stream", out/"init.stream")
    for key, path in p.weights(root, out).items():
        net = p.EEGJEPA().eval().context_encoder
        state = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict({k.removeprefix("context_encoder."): v for k,v in state.items()})
        yield key, net


def probe(x, fit, reps, ids, other=None, normalized=False):
    if other is None and not normalized:
        return p.score(x, fit, reps, ids)
    test = ~fit.repeat(2*reps)
    check(not test[ids].any(), "leakage")
    y = np.tile(np.repeat([0,1], reps), len(fit))
    z = np.asarray(x if other is None else other, float)[test]
    rows = []
    for i in ids:
        train = np.asarray(x[i], float)
        target = np.eye(2)[y[i]]
        pred = kernel(train,z,target) if normalized else p.ridge(train,z,target)
        rows.append((100.*(pred.argmax(1)==y[test])).reshape(-1,2,reps).mean((1,2)))
    return np.stack(rows)


def kernel(train, test, target, alpha=1.):
    mu, sd = train.mean(0), train.std(0)
    scale = np.where(sd>0, sd, 1.)
    a, b = (train-mu)/scale, (test-mu)/scale
    d = (a*a).sum()/len(a)
    check(np.isfinite(d) and d>0, "zero trace")
    offset = target.mean(0)
    return (b@a.T/d) @ np.linalg.solve(a@a.T/d+alpha*np.eye(len(a)), target-offset)+offset


def arms(x):
    parts = x.reshape(len(x),19,15,400).transpose(1,2)
    return parts, parts[:,7].repeat(1,1,15)


def center(z):
    return z.reshape(-1,19,30,200)[:,:,14:16].mean((1,2))


@torch.no_grad()
def encode(net, x, joint):
    result = {}
    for batch in torch.from_numpy(x).split(4):
        def forward(a):
            z = net(a.reshape(len(a),19,-1,200)/100)[-1]
            check(z.shape==(len(a),a.shape[-1]//200*19,200), "tokens")
            return z
        if joint:
            z = forward(batch)
            data = {"J":z.mean(1), "J8":center(z)}
        else:
            parts, tiled = arms(batch)
            data = {f"P{i}":forward(parts[:,i]).mean(1) for i in range(15)}
            data["M"] = torch.stack(list(data.values())).mean(0)
            data["R"] = forward(tiled).mean(1)
        for k,v in data.items():
            result.setdefault(k,[]).append(v)
    return {k:torch.cat(v).numpy() for k,v in result.items()}


def stats(w):
    x = w.astype(float).reshape(19,15,400).transpose(1,0,2)
    power = abs(np.fft.rfft(x))**2
    f = np.fft.rfftfreq(400,1/200)
    bands = np.concatenate([power[:,:,(f>=a)&(f<b)].mean(-1)
                            for a,b in [(1,4),(4,8),(8,13),(13,30),(30,45)]],1)
    sums = x.sum(2)
    second = x@x.transpose(0,2,1)
    within = (second-sums[:,:,None]*sums[:,None,:]/400)/399
    whole = np.cov(w)
    total = sums.sum(0)
    np.testing.assert_allclose((second.sum(0)-np.outer(total,total)/6000)/5999,
                               whole, atol=1e-9, rtol=1e-10)
    ix = np.triu_indices(19)
    return [np.log(bands[7]+1e-12), np.log(bands.mean(0)+1e-12),
            within[7][ix],within.mean(0)[ix],whole[ix]]


def contrast_rows(task, scores):
    rows = []
    for k,(a,b) in scores.items():
        rows.append(p.comparison("arm",task,"16",k,a,b))
    for a,b in [("M","S"),("J","M"),("R","S"),("J","J8"),("J8","S"),("J","R"),
                ("JS","S"),("SJ","J"),("M","position_avg")]:
        rows.append(p.comparison("contrast",task,"16",a+"-"+b,*(scores[a]-scores[b])))
    for k in ("J8","M"):
        np.testing.assert_allclose(scores["J"]-scores["S"],
            scores["J"]-scores[k]+(scores[k]-scores["S"]), atol=1e-12)
    return rows


def stack(cache):
    return {k:np.stack([[cache[s,t][k] for s in p.SEEDS] for t in (0,4000)])
            for k in next(iter(cache.values()))}


def x2(root):
    old = root/"p01"
    manifest = json.loads((old/"manifest.json").read_text())
    data = {}
    for task in p.STATES:
        x, fit = p.dataset(root,task)
        ids = p.designs(task,fit)["16"]
        m = manifest[task]
        check([sha(a.tobytes()) for a in (x,fit,ids)] ==
              [m["x"],m["fit"],m["indices"]["16"]], "cache")
        check(np.array_equal(ids,np.load(old/f"{task}-indices.npz")["16"]), "draws")
        data[task] = x.reshape(-1,19,6000), fit, x.shape[2], ids
    out = freeze(root,"x2",{t:manifest[t] for t in data})
    cache = {t:{} for t in data}
    for joint in (True,False):
        for key,net in students(root,out):
            s,t = key
            for task,(x,fit,r,ids) in data.items():
                z = encode(net,x,joint)
                if joint:
                    prior = np.load(old/f"{s}-{t}-{task}.npz")["mean"]
                    check(np.array_equal(z["J"],prior), "J feature replay")
                    scores = cache[task][key] = {"J":probe(z["J"],fit,r,ids)}
                    ref = np.load(old/"paired.npz")[task+"_16_mean"][int(t>0),p.SEEDS.index(s)]
                    check(np.array_equal(scores["J"],ref), "J paired replay")
                else:
                    scores = cache[task][key]
                    j = np.load(out/f"{task}-{s}-{t}.npz")
                    z["J8"] = j["J8"]
                    scores.update({k:probe(v,fit,r,ids) for k,v in z.items()})
                    scores.update(S=scores["P7"],JS=probe(j["J"],fit,r,ids,z["P7"]),
                                  SJ=probe(z["P7"],fit,r,ids,j["J"]),
                                  position_avg=np.mean([scores[f"P{i}"] for i in range(15)],0))
                np.savez(out/f"{task}-{s}-{t}{'' if joint else '-short'}.npz",**z)
            print("joint" if joint else "short",key,time.ctime(),flush=True)
    rows = []
    for task,(x,fit,r,ids) in data.items():
        scores = stack(cache[task])
        np.savez(out/f"{task}-paired.npz",**scores)
        rows.extend(contrast_rows(task,scores))
        classic = [np.repeat(probe(np.stack(v),fit,r,ids)[None],3,0)
                   for v in zip(*(stats(w) for w in x))]
        for a,b,k in [(0,1,"bands_S_M"),(2,3,"cov_S_M"),(2,4,"cov_S_J"),(3,4,"cov_M_J")]:
            rows.append(p.comparison("classic",task,"16",k,classic[a],classic[b]))
    p.write(out/"x2.csv",rows)


if __name__=="__main__":
    os.umask(0o077)
    start = time.monotonic()
    print(platform.platform(),sys.version,torch.__version__,np.__version__,
          torch.get_num_threads(),torch.get_num_interop_threads(),time.ctime(),flush=True)
    x2(Path(sys.argv[1]).resolve())
    print("seconds",time.monotonic()-start)
