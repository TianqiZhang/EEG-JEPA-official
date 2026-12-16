"""Locked P01 development analysis. CPU only, no training or remote access."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import torch

from research.follow_screen import TASKS, evaluate
from research.probe import targets
from research.readout import pools
from research.train import EEGJEPA
from research.transfer import EVAL, draw, interval, ridge

SEEDS = (42, 137, 3072)
STATES = ("eyes", "sleep")
BUDGETS = (4, 16, 64, "all")
DRAWS = EVAL["label_draw_seeds"]
SPEC = {"eyes": (30, 13, 1, 1, 6000), "sleep": (32, 16, 4, 1, 6000),
        "mi": (27, 12, 8, 2, 400), "erp": (9, 4, 8, 2, 200)}
HERE = Path(__file__).resolve().parent


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def weights(root, out):
    log = (root/"p00_final.log").read_text().splitlines()
    rows = [s.split() for s in log if " read " in s]
    check(sha("".join(" ".join(r)+"\n" for r in rows).encode()) ==
          "11c0294db653ad60afd1b79e33fc082407af59fbc0133d84e19ea1179d1a9bda", "inventory")
    inventory = {(int(r[0]),int(r[1])):r[-2:] for r in rows}
    init = {int(r[1]):r[8] for r in map(str.split,log) if r[0]=="config"}
    cache = root/"screen-readouts"
    exported,done = json.loads((cache/"verified-snapshot.json").read_text())
    check(done, "incomplete screen")
    models = {}
    expected = EEGJEPA().context_encoder.state_dict()
    with (out/"init.stream").open("rb") as f:
        for seed in SEEDS:
            s,fp,source,n,h = json.loads(f.readline())
            check(s==seed and fp==init[s] and source==inventory[s,0][0], "initial fingerprint")
            initial = f.read(n)
            final = (cache/f"{seed}-A.pt").read_bytes()
            check(len(initial)==n and sha(initial)==h and sha(final)==exported[f"{seed}-A"], "transfer")
            for step,buf in [(0,initial),(4000,final)]:
                state = torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True)
                check(set(state)=={"context_encoder."+k for k in expected} and len(state)==217, "keys")
                dig = {}
                for k,v in state.items():
                    check(v.dtype==torch.float32 and v.shape==expected[k.split(".",1)[1]].shape,
                          "student metadata")
                    dig[k] = sha(v.contiguous().numpy().tobytes())
                check(sha(json.dumps(dig,sort_keys=True).encode())==inventory[seed,step][1], "student hash")
                path = out/f"{seed}-init.pt" if not step else cache/f"{seed}-A.pt"
                if not step:
                    path.write_bytes(buf)
                models[seed,step] = path
        check(not f.read(1), "trailing data")
    return models


def dataset(root,task):
    n,m,r,w,length = SPEC[task]
    with np.load(root/task/("mi.npz" if task=="mi" else "pairs.npz")) as d:
        x,fit = d["x"],d["fit"]
    if task=="eyes":
        x = x[:,:,None,None]
    check(x.shape==(n+m,2,r,w,19,length) and x.dtype==np.float32 and np.isfinite(x).all(), "data")
    check(fit.shape==(n+m,) and fit.dtype==bool and fit.sum()==n, "split")
    return x,fit


def designs(task,fit):
    reps = SPEC[task][2]
    train = np.flatnonzero(fit)
    mask = fit.repeat(2*reps)
    y = np.tile(np.repeat([0,1],reps),len(fit))
    plans = {}
    for b in BUDGETS:
        if b!="all" and b>len(train)*reps:
            continue
        ids = []
        for seed in DRAWS[:1] if b=="all" else DRAWS:
            if task=="eyes":
                people = np.random.default_rng(seed).permutation(train)
                if b!="all":
                    people = people[:b]
                idx = (2*people[:,None]+np.arange(2)).ravel()
            else:
                idx = np.flatnonzero(mask)[draw(y[mask],seed,b)]
            ids.append(idx)
        plans[str(b)] = np.stack(ids)
    if task=="sleep":
        layouts = {4:[],8:[],16:[]}
        for seed in DRAWS:
            rng = np.random.default_rng(seed)
            people = rng.permutation(train)
            win = np.stack([[rng.permutation(reps) for _ in range(2)] for _ in people])
            indices = people[:,None,None]*8+np.arange(2)[None,:,None]*4+win
            for count in layouts:
                layouts[count].append(indices[:count,:,:16//count].ravel())
        plans.update({f"D{k}":np.stack(v) for k,v in layouts.items()})
    for key,arr in plans.items():
        check(mask[arr].all() and all(len(set(row))==len(row) for row in arr), "leakage or duplicates")
        check((y[arr].sum(1)*2==arr.shape[1]).all(), "unbalanced")
        if key.startswith("D"):
            for row in arr:
                block = np.bincount(row//reps,minlength=2*len(fit)).reshape(-1,2)
                check((block[:,0]==block[:,1]).all() and (block[:,0]>0).sum()==int(key[1:])
                      and block.max()==16//int(key[1:]), "D design")
    return plans


def score(x,fit,reps,indices):
    x = np.asarray(x,dtype=np.float64)
    y = np.tile(np.repeat([0,1],reps),len(fit))
    test = ~fit.repeat(2*reps)
    check(len(x)==len(y) and not test[indices].any() and np.isfinite(x).all(), "split or features")
    rows = []
    for idx in indices:
        pred = ridge(x[idx],x[test],np.eye(2)[y[idx]]).argmax(1)
        rows.append((100.*(pred==y[test])).reshape(-1,2,reps).mean((1,2)))
    return np.stack(rows)


@torch.no_grad()
def extract(net,x,state):
    result = {}
    for batch in torch.from_numpy(x).split(4):
        z = net(batch.reshape(-1,19,x.shape[-1]//200,200)/100)[-1]
        feats = pools(z)
        check(torch.equal(feats["mean"],z.mean(1)), "pool order")
        for k in (("mean","std","time") if state else ("mean",)):
            result.setdefault(k,[]).append(feats[k])
    return {k:torch.cat(v).numpy() for k,v in result.items()}


def verify_old(root,models,out):
    report = (HERE/"SCREEN_RESULTS.md").read_text()
    records = {}
    for seed in SEEDS:
        old = json.loads((root/"screen-readouts"/f"{seed}-A.json").read_text())
        new = evaluate(root,models[seed,4000])
        check(set(new)==set(old) and len(new)==6, "tasks")
        cells = [f"{new[t]['curve']['16']:.2f}" for t in TASKS]
        check("| "+" | ".join([f"{seed}-A"]+cells)+" |" in report, "historic table")
        for task,v in new.items():
            check(np.array_equal(v["paired"],old[task]["paired"]), f"historic paired {seed} {task}")
            check(v["curve"]==old[task]["curve"], f"historic curve {seed} {task}")
        records[seed] = new
        print("replay",seed,cells,flush=True)
    (out/"replay.json").write_text(json.dumps(records))
    return records


def collect(root,out,models,plans,old):
    curves = {}
    for (seed,step),path in sorted(models.items(),key=lambda z:-z[0][1]):
        net = EEGJEPA().eval().context_encoder
        weights = torch.load(path,map_location="cpu",weights_only=True)
        net.load_state_dict({k.removeprefix("context_encoder."):v for k,v in weights.items()})
        for task in TASKS:
            data,fit = dataset(root,task)
            n,_,reps,windows,_,length = data.shape
            for i in range(windows):
                key = task if i==windows-1 else task+"_pre"
                samples = data[:,:,:,i].reshape(-1,19,length)
                z = extract(net,samples,task in STATES)
                np.savez(out/f"{seed}-{step}-{key}.npz",**z)
                if step:
                    curve = {}
                    for b,idx in plans[task].items():
                        if b.startswith("D"):
                            continue
                        values = score(z["mean"],fit,reps,idx)
                        if b=="16":
                            check(np.array_equal(values,old[seed][key]["paired"]), "new paired "+key)
                        curve[b] = float(values.mean())
                    expected = old[seed][key]["curve"]
                    check(curve.keys()==expected.keys() and all(abs(v-expected[b])<1e-10
                          for b,v in curve.items()), "new curve "+key)
                    curves[seed,key] = curve
        print("features",seed,step,"verified",flush=True)
    check(len(curves)==18,"new path incomplete")


def summary(delta):
    """Paired percentage points, axes = training seed, draw, test person."""
    v = interval(delta,confidence=.95)
    by_seed = delta.mean((1,2))
    by_person = delta.mean((0,1))
    leave_seed = (by_seed.sum()-by_seed)/(len(by_seed)-1)
    leave_person = (by_person.sum()-by_person)/(len(by_person)-1)
    result = dict(delta=v["mean"],low=v["ci"][0],high=v["ci"][1],
                  drop_seed_min=leave_seed.min(),drop_seed_max=leave_seed.max(),
                  drop_person_min=leave_person.min(),drop_person_max=leave_person.max())
    for seed,block in zip(SEEDS,delta,strict=True):
        samples = block.mean(1)
        result[f"delta_{seed}"] = samples.mean()
        result[f"p10_{seed}"],result[f"p90_{seed}"] = np.quantile(samples,[.1,.9])
    return result


def comparison(table,task,budget,contrast,left,right):
    check(left.shape==right.shape, "unmatched")
    row = dict(table=table,task=task,budget=budget,contrast=contrast,
               draws=left.shape[1],test_people=left.shape[2],
               start=left.mean(),end=right.mean(),**summary(right-left))
    for seed,x,y in zip(SEEDS,left,right,strict=True):
        row[f"start_{seed}"],row[f"end_{seed}"] = x.mean(),y.mean()
    return row


def write(path,rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        for row in rows:
            check(row.keys()==rows[0].keys(), "column mismatch")
            writer.writerow({k:f"{v:.9f}" if isinstance(v,(np.floating,float)) else v
                             for k,v in row.items()})


def classify(root,out,plans):
    cache = {}
    def pair(task,b,head="mean"):
        base = task.removesuffix("_pre")
        key = (task,b,head)
        if key not in cache:
            _,fit = dataset(root,base)
            blocks = []
            for step in (0,4000):
                values = []
                for seed in SEEDS:
                    with np.load(out/f"{seed}-{step}-{task}.npz") as z:
                        values.append(score(z[head],fit,SPEC[base][2],plans[base][b]))
                blocks.append(np.stack(values))
            cache[key] = blocks
        return cache[key]

    rows = [comparison("A",t,"16","mean",*pair(t,"16")) for t in STATES]
    write(out/"primary.csv",rows)
    print("A ready",flush=True)
    for task in (*TASKS,"mi_pre","erp_pre"):
        for b in map(str,BUDGETS):
            if b in plans[task.removesuffix("_pre")]:
                rows.append(comparison("B",task,b,"mean",*pair(task,b)))
    for task in STATES:
        a,b = pair(task,"16")
        c,d = pair(task,"16","std")
        check(np.array_equal((d-c)-(b-a),(d-b)-(c-a)),"interaction")
        for contrast,l,r in [("std",c,d),("U0",a,c),("U4000",b,d),("I",b-a,d-c)]:
            rows.append(comparison("C",task,"16",contrast,l,r))
    for people in (4,8,16):
        rows.append(comparison("D","sleep","16",f"{people}x{16//people}",
                               *pair("sleep",f"D{people}")))
    write(out/"classification.csv",rows)
    np.savez(out/"paired.npz",**{"_".join(k):np.array(v) for k,v in cache.items()})


def regression(y,pred,reps):
    """pred = [method, seed, window, channel]. Same person resamples and masks."""
    n = len(y)//reps
    check(n>=2 and pred.shape[-2:]==y.shape and np.isfinite(pred).all()
          and np.isfinite(y).all(), "regression input")
    rng = np.random.default_rng(EVAL["bootstrap_seed"])
    weights = np.stack([np.bincount(rng.choice(n,n),minlength=n)
                        for _ in range(EVAL["bootstrap_repeats"])])
    # First row = observed; last n rows = delete one test person.
    w = np.vstack([np.ones(n),weights,1-np.eye(n)])
    z = (y-y.mean(0)).reshape(n,reps,-1)
    total = w@(z*z).sum(1)
    ss = total-(w@z.sum(1))**2/(w.sum(1,keepdims=True)*reps)
    mask = ss > 64*np.finfo(float).eps*np.maximum(total,1.)
    check(mask.any(1).all(),"all dimensions degenerate")
    den = np.where(mask,ss,1.)
    scores = []
    for model in pred:
        values = []
        for x in model:
            err = (x-y).reshape(n,reps,-1)
            rss = w@(err*err).sum(1)
            values.append(np.where(mask,1-rss/den,0).sum(1)/mask.sum(1))
        scores.append(values)
    return np.array(scores),(~mask).sum(1)


def signals(root,out):
    rows = []
    for task in STATES:
        x,fit = dataset(root,task)
        reps = SPEC[task][2]*2
        fit = fit.repeat(reps)
        ymap = targets(x.reshape(-1,19,6000))
        for target,heads in [("alpha",["mean"]),("change",["mean","time"])]:
            y = ymap[target]
            const = np.broadcast_to(y[fit].mean(0),y[~fit].shape)
            preds = {"constant":[const]*len(SEEDS)}
            for head in heads:
                for step in (0,4000):
                    group = []
                    for s in SEEDS:
                        with np.load(out/f"{s}-{step}-{task}.npz") as z:
                            feats = z[head].astype("f8")
                        group.append(ridge(feats[fit],feats[~fit],y[fit]))
                    preds[head+str(step)] = group
            scores,masked = regression(y[~fit],np.array(list(preds.values())),reps)
            values = dict(zip(preds,scores,strict=True))
            for h in heads:
                values[h+"_G"] = values[h+"4000"]-values[h+"0"]
            if target=="change":
                for suffix in ("0","4000","_G"):
                    values["time_minus_mean"+suffix] = values["time"+suffix]-values["mean"+suffix]
            end = EVAL["bootstrap_repeats"]+1
            for method,arr in values.items():
                v = arr.mean(0)
                lo,hi = np.quantile(v[1:end],[.025,.975])
                per = arr[:,0]
                leave = (per.sum()-per)/(len(SEEDS)-1)
                rows.append(dict(task=task,target=target,metric=method,r2_or_difference=v[0],
                                 low=lo,high=hi,masked=masked[0],max_masked_boot=masked[1:end].max(),
                                 boot_with_masks=np.count_nonzero(masked[1:end]),
                                 max_masked_leave=masked[end:].max(),
                                 drop_seed_min=leave.min(),drop_seed_max=leave.max(),
                                 drop_person_min=v[end:].min(),drop_person_max=v[end:].max(),
                                 **{f"seed_{s}":a for s,a in zip(SEEDS,per,strict=True)}))
    write(out/"signals.csv",rows)


def audit(root,bids,out):
    import sqlite3
    db = root/"records-5290cdf61a567dca2873e00d0272bed68d660f79c98c783b07da5ddac29e70a6.sqlite"
    check(sha(db.read_bytes())==db.stem[8:],"snapshot")
    conn = sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True)
    conn.row_factory = sqlite3.Row
    seen = set()
    plans,manifest = {},{}
    for task,code,salt,cut in [("eyes","on004148","eye-v1",40),("mi","nm000246","mi-v1",34),
                               ("erp","nm000211","nm000211",10),("sleep","on007181","on007181",38)]:
        rows = {r["delivery_id"]:r for r in conn.execute(
            "SELECT * FROM recordings WHERE dataset_id=?",(code,))
            if task!="eyes" or r["task"] in ("eyesopen","eyesclosed")}
        ids = sorted({r["subject"] for r in rows.values()},key=lambda s:sha((salt+"/"+s).encode()))
        ledger = (root/task/"ledger.json").read_bytes()
        log = json.loads(ledger)
        x,fit = dataset(root,task)
        stride = 2 if task=="eyes" else 1
        people = [v[0] for v in log[::stride]]
        check(len(log)==len(x)*stride and len(set(people))==len(x) and
              people==[v for v in ids if v in people] and
              list(fit)==[ids.index(v)<cut for v in people] and
              len({v[1] for v in log})==len(log),"person order")
        for w in x.reshape(-1,19,x.shape[-1]):
            digest = sha(w.tobytes())
            check(digest not in seen,"duplicate")
            seen.add(digest)
        for j,(sid,i,admission,tsv,ix,*tail) in enumerate(log):
            r = rows[i]
            check(sid==people[j//stride]==r["subject"] and
                  (not r["admission_sha256"] or admission==r["admission_sha256"]),"record")
            if task=="eyes":
                check(r["task"]==["eyesopen","eyesclosed"][j%2] and
                      sha(x[j//2,j%2,0,0].tobytes())==tail[0],"eye order")
                continue
            f = bids/code/(r["relative_path"].rsplit("_eeg.",1)[0]+"_events.tsv")
            raw = f.read_bytes()
            check(sha(raw)==tsv,"event file")
            events = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")),delimiter="\t"))
            if task=="sleep":
                check(len(set(ix))==len(ix)==8,"epochs")
                for k,t in enumerate(ix):
                    e = events[t//7680]
                    check(float(e["onset"])*256==t and float(e["duration"])==30 and
                          float(e["offset"])==0 and e["stage"]==["N2","REM"][k//4],"stage")
            else:
                times = sum(ix,[]) if task=="mi" else ix
                labels = ["left_hand","right_hand"] if task=="mi" else ["Target","NonTarget"]
                check(len(times)==16 and min(np.diff(sorted(times))) >=
                      (6000 if task=="mi" else 2000),"trial overlap")
                selected = [v for v in events if v["trial_type"] in labels and int(v["sample"]) in times]
                index = {int(e["sample"]):e for e in selected}
                check(len(selected)==len(index)==16,"ambiguous events")
                for k,t in enumerate(times):
                    e = index[t]
                    check(e["trial_type"]==labels[k//8] and abs(float(e["onset"])*1000-t)<=.51,"cue")
        plans[task] = designs(task,fit)
        manifest[task] = dict(ledger=sha(ledger),x=sha(x.tobytes()),fit=sha(fit.tobytes()),
                              indices={k:sha(v.tobytes()) for k,v in plans[task].items()})
        np.savez(out/(task+"-indices.npz"),**plans[task])
    (out/"manifest.json").write_text(json.dumps(manifest,sort_keys=True))
    check(len(seen)==2134,"count")
    return plans


def main():
    p = argparse.ArgumentParser()
    p.add_argument("private",type=Path)
    p.add_argument("bids",type=Path)
    args = p.parse_args()
    os.umask(0o077)
    root = args.private.resolve()
    out = (root/"p01").resolve()
    check(not out.is_relative_to(HERE.parent) and out.is_relative_to(root),"private output")
    print(platform.platform(),sys.version,torch.__version__,np.__version__,
          torch.get_num_threads(),torch.get_num_interop_threads(),
          subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
          sha(Path(__file__).read_bytes()),flush=True)
    models = weights(root,out)
    plans = audit(root,args.bids,out)
    print("weights, windows, draws OK",flush=True)
    old = verify_old(root,models,out)
    collect(root,out,models,plans,old)
    classify(root,out,plans)
    signals(root,out)
    print("A-E done",flush=True)


if __name__=="__main__":
    main()
