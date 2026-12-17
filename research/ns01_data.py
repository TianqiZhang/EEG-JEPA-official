"""NS01 private auditory admission, no classifier."""
import csv
import json
import os
import sqlite3
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

from research.eyes import inside, NAMES
from research.p01 import check, sha
from research.scales import names

from research.ns01_words import car, inspect_words

DATA = "on003522"
DB = "5290cdf61a567dca2873e00d0272bed68d660f79c98c783b07da5ddac29e70a6"


def inspect(row,root,bids):
    path = inside(bids,row["relative_path"])
    buf = inside(root,row["admission"]).read_bytes()
    a = json.loads(buf)
    b = a["binding"]
    plan = b["plan"]
    sig = plan["source_signature"]
    check(plan["relative_path"]==row["relative_path"] and plan["dataset_id"]==DATA
          and a["scope"]=="training_only_output" and plan["reference"]=="CPz"
          and (not row["admission_sha256"] or sha(buf)==row["admission_sha256"]), "binding")
    event = path.with_name(path.name.rsplit("_eeg.",1)[0]+"_events.tsv")
    check(path.with_suffix(".fdt").is_file() and path.stat().st_size<20000000,"external")
    eeg = loadmat(path,simplify_cells=True)["EEG"]
    if eeg["pnts"]!=sig["n_samples"]:
        return {"reason":"pnts"}
    with event.open(encoding="utf-8-sig") as f:
        events = list(csv.DictReader(f,delimiter="\t"))
    check(eeg["srate"]==sig["sfreq"]==500 and sig["kind"]=="continuous","clock")
    tones,other = [],[]
    for e,m in zip(events,eeg["event"],strict=True):
        t = float(e["onset"])*500
        check(abs(t-round(t))<=.01 and abs(m["latency"]-1-round(t))<=.01 and
              m["type"].strip()==e["value"].strip(),"trigger")
        if "Tone" in e["trial_type"]:
            check(e["trial_type"]=={"S200":"Target Tone","S201":"Standard Tone",
                                     "S202":"Novel Tone"}[e["value"]],"label")
            tones.append((round(t),e["trial_type"][0]))
        else:
            other.append(round(t))
    seq = "".join(v for _,v in tones)
    if Counter(seq)!={"N":38,"T":38,"S":184}:
        return {"reason":"structure"}
    t = [v for v,_ in tones]
    gap = np.flatnonzero(np.diff(t)>2500)+1
    check(len(gap)==1,"block")
    cut = int(gap[0])
    spans = [s for s in a["segments"] if s["status"]=="ACCEPT"
             and "pre_record_exclusion_status" not in s and
             set(NAMES)<=set(names(s["effective_channels"]))]
    picked = []
    for k in "NS":
        for i in range(1,len(t)-1):
            if seq[i]!=k or seq[i-1]!="S" or not 625<=t[i]-t[i-1]<=1250 or t[i+1]-t[i]<500:
                continue
            y = (t[i]*2+4)//5
            j = next((j for j,s in enumerate(spans) if
                      s["parent_output_start"]<=y-200 and y+200<=s["parent_output_stop"]),None)
            if j is not None and all(abs(y-u)>=400 for _,u,_ in picked):
                picked.append((i,y,j))
    candidates = []
    for i,y,j in sorted(picked):
        left,right = (0,cut) if i<cut else (cut,len(t))
        if i-left<2 or seq[i-2:i]!="SS" or not 625<=t[i-1]-t[i-2]<=1250:
            continue
        if any(abs(u-t[i])<=505 for u in other):
            continue
        candidates.append(dict(i=i,y=y,j=j,label=int(seq[i]=="N"),block=int(left>0),
                               pos=(i-left)/(right-left),dt=(t[i]-t[i-1])/500,
                               dt2=(t[i-1]-t[i-2])/500))
    return dict(seq=seq,candidates=candidates,spans=spans,report=sha(buf),
                events=sha(event.read_bytes()),size=b["size"],mtime=b["mtime_ns"])


def match(a,b):
    if min(len(a),len(b))<4:
        return []
    # Exactly four real edges via unmatchable dummy-to-dummy edges.
    cost = np.zeros((len(a)+len(b)-4,)*2)
    cost[len(a):,len(b):] = np.inf
    cost[:len(a),:len(b)] = [[abs(x["i"]-y["i"])/40+abs(x["dt"]-y["dt"])/.25
                               for y in b] for x in a]
    i,j = linear_sum_assignment(cost)
    return [(a[u],b[v]) for u,v in zip(i,j) if u<len(a) and v<len(b)]


def read(row,log,root,out):
    path = inside(root,row["output"])
    st = path.stat()
    check(st.st_size==log["size"]==row["output_bytes"] and
          max(abs(st.st_mtime_ns-z) for z in [log["mtime"],row["output_mtime_ns"]])<=100,"stat")
    xs = []
    with h5py.File(path,"r") as h:
        a = h.attrs
        check(a["schema"]==row["output_schema"]=="converterv2-training/1" and
              a["unit"]=="uV" and a["sfreq"]==200 and a["complete"] and a["reference"]==("n/a" if "hand" in log else "CPz"),"format")
        for v in log["candidates"]:
            s = log["spans"][v["j"]]
            g = h[s["group"]]
            offset = s["parent_output_start"]
            pos = json.loads(g.attrs["source_position_json"])
            check(g.attrs["source_sfreq"]==500 and pos["achieved_output_sfreq"]==200
                  and g.attrs["parent_output_start"]==offset and
                  abs(pos["start_sample_fractional"]-offset*2.5)<.01,"mapping")
            labels = names(g["channel_names"].asstr()[:])
            check(all(labels.count(n)==1 for n in NAMES),"names")
            i = v["y"]-offset
            check(s["output_start"]<=i-200 and i+200<=s["output_stop"],"bounds")
            x = g["eeg"][:,i-200:i+200][[labels.index(n) for n in NAMES]].astype("f4")
            x = x.reshape(19,2,200).transpose(1,0,2)
            if "hand" in log:
                v["raw_peak"] = bool(abs(x).max()>=100)
                x = car(x)
            v["hashes"] = [sha(u.tobytes()) for u in x]
            v["qc"] = ("finite" if not np.isfinite(x).all() else "peak" if abs(x).max()>=100
                       else "flat" if np.ptp(x,axis=2).min()<=1e-6 else "ok")
            v["index"] = len(xs)
            xs.append(x)
    np.save(out,np.array(xs))


def main(private,root,bids,out):
    check(out.is_relative_to(private) and not private.is_relative_to(Path(__file__).resolve().parents[1]),"private")
    out.mkdir(mode=0o700)
    db = private/f"records-{DB}.sqlite"
    check(sha(db.read_bytes())==DB,"db")
    c = sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)
    c.row_factory = sqlite3.Row
    visual = bids.name=="on007172"
    check(visual or bids.name==DATA,"dataset")
    rows = list(c.execute("select * from recordings where dataset_id=? order by relative_path",(bids.name,)))
    if visual:
        rows = [r for r in rows if r["task"]=="words"]
    with (bids/"participants.tsv").open(encoding="utf-8-sig") as f:
        people = {v["participant_id"][4:]:(v["participant_id"] if visual else v["Original_ID"]) for v in csv.DictReader(f,delimiter="\t")}
    counts = Counter(people.values())
    groups = sorted(counts,key=lambda s:(sha(("ns-erp-v1/"+bids.name+"/"+s).encode()),s))
    check((len(rows),len(groups),len(people))==((100,100,100) if visual else (196,95,96)),"cohort")
    scan = inspect_words if visual else inspect
    with ThreadPoolExecutor(4) as pool:
        logs = list(pool.map(lambda r:scan(r,root,bids),rows))
    seqs = Counter(v["seq"] for v in logs if "seq" in v)
    jobs = []
    for i,(r,v) in enumerate(zip(rows,logs)):
        key = people[r["subject"]]
        v.update(group=groups.index(key),id=r["delivery_id"])
        if "reason" in v:
            continue
        if counts[key]>1 or seqs[v["seq"]]>1:
            v["reason"]="identity_or_sequence"
            continue
        if min(Counter((u["block"],u["label"]) for u in v["candidates"])[b,k]
               for b in range(2) for k in range(2))<4:
            v["reason"]="capacity"
            continue
        jobs.append(i)
    print("metadata",len(jobs),Counter(v.get("reason") for v in logs),flush=True)
    check(len(jobs)==(99 if visual else 151),"inventory")
    with ThreadPoolExecutor(3) as pool:
        for n,_ in enumerate(pool.map(lambda i:read(rows[i],logs[i],root,out/f"{i}.npy"),jobs)):
            if n%25==0:
                print(n,time.ctime(),flush=True)
    hits = Counter(h for i in jobs for v in logs[i]["candidates"] for h in v["hashes"])
    data,meta,fit = [],[],[]
    for group in range(len(groups)):
        for i in jobs:
            l = logs[i]
            if l["group"]!=group:
                continue
            valid = [v for v in l["candidates"] if v["qc"]=="ok" and all(hits[h]==1 for h in v["hashes"])]
            pairs = []
            for b in range(2):
                pairs.extend(match(*[[v for v in valid if v["block"]==b and v["label"]==k]
                                     for k in range(2)]))
            if len(pairs)==8:
                x = np.load(out/f"{i}.npy")
                ix = [[v["index"] for v in pair] for pair in pairs]
                l["selected"] = ix
                data.append(x[ix])
                meta.append([[[v[k] for k in ("block","pos","dt","dt2")] for v in pair] for pair in pairs])
                fit.append(group<(66 if visual else 63))
                break
    print("qc",Counter((v["label"],v["qc"]) for i in jobs for v in logs[i]["candidates"]),
          "duplicates",sum(n>1 for n in hits.values()),"fit/test",sum(fit),len(fit)-sum(fit))
    buf = json.dumps(logs,sort_keys=True).encode()
    (out/"ledger.json").write_bytes(buf)
    print("ledger",sha(buf))
    if sum(fit)>=32 and len(fit)-sum(fit)>=20:
        np.savez(out/"data.npz",x=np.array(data),meta=np.array(meta),fit=np.array(fit))


if __name__=="__main__":
    os.umask(0o077)
    start = time.monotonic()
    main(*(Path(v).resolve() for v in sys.argv[1:]))
    print("seconds",time.monotonic()-start)
