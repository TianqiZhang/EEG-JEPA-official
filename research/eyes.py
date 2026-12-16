"""Private on004148 development pair extraction and scoring, see DEV.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import h5py
import numpy as np
import torch
from research.pilot import CHANNELS, inside, check
from research.train import EEGJEPA, PLAN
from research.transfer import ridge, interval

NAMES = [dict(T3="T7",T4="T8",T5="P7",T6="P8").get(c,c) for c in CHANNELS]


def window(root,row):
    raw = inside(root,row["admission"]).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    check(not row["admission_sha256"] or digest==row["admission_sha256"],"report")
    report = json.loads(raw)
    b = report["binding"]
    plan = b["plan"]
    scope = {"converterv2-training/1":"training_only_output",
             "converterv2-signal/1":"quality_annotated_output"}
    check(report["schema"]=="converterv2-admission/1" and
          report["scope"]==scope[row["output_schema"]] and
          plan["relative_path"]==row["relative_path"] and
          plan["dataset_id"]==row["dataset_id"]=="on004148","binding")
    with inside(root,row["output"]).open("rb") as f:
        st = os.fstat(f.fileno())
        check(st.st_size==b["size"]==row["output_bytes"] and
              max(abs(st.st_mtime_ns-t) for t in [row["output_mtime_ns"],b["mtime_ns"]])<=100,"stat")
        with h5py.File(f) as h:
            a = h.attrs
            check(a["unit"]=="uV" and a["sfreq"]==200 and a["complete"] and
                  a["schema"]==row["output_schema"] and a["reference"]=="FCz","format")
            for s in report["segments"]:
                if s["status"]!="ACCEPT" or "pre_record_exclusion_status" in s:
                    continue
                if not set(NAMES)<=set(c.upper() for c in s["effective_channels"]):
                    continue
                g = h[s["group"]]
                names = [c.upper() for c in g["channel_names"].asstr()[:]]
                check(len(set(names))==len(names),"channel")
                picks = [names.index(c) for c in NAMES]
                for i in range(s["output_start"],s["output_stop"]-5999,6000):
                    x = g["eeg"][:,i:i+6000][picks].astype("f4")
                    check(x.shape==(19,6000),"short")
                    if np.isfinite(x).all() and np.abs(x).max()<100 and np.ptp(x,axis=1).min()>1e-6:
                        return x, [row["delivery_id"],digest,s["group"],i]
    return None


def extract(db,root,out):
    with db.open("rb") as f:
        check(hashlib.file_digest(f,"sha256").hexdigest()==db.stem.removeprefix("records-"),"snapshot")
    conn = sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True)
    conn.row_factory = sqlite3.Row
    rows = list(conn.execute("""SELECT * FROM recordings WHERE dataset_id='on004148'
                            AND task IN ('eyesopen','eyesclosed') ORDER BY delivery_id"""))
    ids = sorted({r["subject"] for r in rows},key=lambda s:hashlib.sha256(("eye-v1/"+s).encode()).digest())
    check(len(ids)==60 and all(ids),"unexpected cohort")
    seen,ledger,x,fit = set(),[],[],[]
    for j,sid in enumerate(ids):
        pair = []
        for task in ("eyesopen","eyesclosed"):
            for r in rows:
                if r["subject"]==sid and r["task"]==task:
                    result = window(root,r)
                    if result is not None:
                        pair.append(result)
                        break
        if len(pair)==2:
            for w,meta in pair:
                key = hashlib.sha256(w.tobytes()).hexdigest()
                check(key not in seen,"duplicate")
                seen.add(key)
                ledger.append([sid,*meta,key])
            x.append([w for w,_ in pair])
            fit.append(j<40)
        if j%10==9:
            print(j+1,len(x),flush=True)
    (out/"ledger.json").write_text(json.dumps(ledger))
    np.savez(out/"pairs.npz",x=x,fit=fit)


def features(x):
    yield "raw",x.reshape(len(x),-1)
    power = np.abs(np.fft.rfft(x))**2
    f = np.fft.rfftfreq(x.shape[-1],1/200)
    bands = [np.log(power[:,:,(f>=a)&(f<b)].mean(-1)+1e-12)
             for a,b in [(1,4),(4,8),(8,13),(13,30),(30,45)]]
    cov = np.stack([np.cov(w)[np.triu_indices(19)] for w in x])
    yield "bands_cov",np.concatenate(bands+[cov],1)


@torch.no_grad()
def encode(x,path):
    model = EEGJEPA().eval()
    state = torch.load(path,map_location="cpu",weights_only=False)
    if state and all(k.startswith("context_encoder.") for k in state):
        model.context_encoder.load_state_dict({k.split(".",1)[1]:v for k,v in state.items()})
    else:
        model.load_state_dict(state.get("model",state))
    return torch.cat([model.context_encoder(b.reshape(len(b),19,-1,200)/100)[-1].mean(1)
                      for b in torch.from_numpy(x).split(4)]).double().numpy()


def score(x,fit):
    x = x.astype("f8")
    train = np.flatnonzero(fit)
    y = np.tile([0,1],len(fit))
    test = ~fit.repeat(2)
    result = {}
    for count in PLAN["eval"]["labels_per_class"]:
        if count!="all" and count>len(train):
            continue
        draws = []
        for seed in PLAN["eval"]["label_draw_seeds"]:
            chosen = np.random.default_rng(seed).permutation(train)
            if count!="all":
                chosen = chosen[:count]
            idx = (chosen[:,None]*2+np.arange(2)).ravel()
            pred = ridge(x[idx],x[test],np.eye(2)[y[idx]]).argmax(1)
            draws.append((pred==y[test]).reshape(-1,2).mean(1)*100)
        result[str(count)] = np.array(draws)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--extract",nargs=2,type=Path)
    p.add_argument("--models",nargs="+",type=Path)
    args = p.parse_args()
    os.umask(0o077)
    check(not args.out.resolve().is_relative_to(Path(__file__).resolve().parents[1]),"private output")
    if args.extract:
        args.out.mkdir()
        extract(*args.extract,args.out)
    if args.models:
        data = np.load(args.out/"pairs.npz")
        x = data["x"].reshape(-1,19,6000)
        fit = data["fit"]
        print("fit/test",fit.sum(),(~fit).sum(),flush=True)
        ref = baseline = None
        for i,path in enumerate(args.models):
            result = score(encode(x,path),fit)
            if ref is None:
                ref = result["16"]
            if i==1:
                baseline = result["16"]
            diff = interval((result["16"]-ref)[None],.95)
            print(i,{k:float(v.mean()) for k,v in result.items()},"vs init",diff["ci"],
                  "vs A",interval((result["16"]-baseline)[None],.95)["ci"]
                  if baseline is not None else None,flush=True)
        for name,z in features(x):
            result = score(z,fit)
            print(name,{k:float(v.mean()) for k,v in result.items()},"vs A",
                  interval((result["16"]-baseline)[None],.95)["ci"]
                  if baseline is not None else None,flush=True)


if __name__=="__main__":
    main()
