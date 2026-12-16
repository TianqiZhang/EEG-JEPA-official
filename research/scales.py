"""Exploratory probes with explicit BIDS event and delivery-clock binding."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3

import h5py
import numpy as np

from research.eyes import check,inside,NAMES

# dataset, people, fit, per class, source rate, samples per window
SPECS = {"erp":("nm000211",15,10,8,1000,200),"sleep":("on007181",58,38,4,256,6000)}
ALIASES = dict(T3="T7",T4="T8",T5="P7",T6="P8")


def names(values):
    keys = [s.upper().split("-")[0] for s in values]
    return [ALIASES.get(s,s) for s in keys]


def candidates(task,rows,length):
    events = [[],[]]
    if task=="sleep":
        if abs(len(rows)*30*256-length)>256:
            return events
        for index,r in enumerate(rows):
            if float(r["offset"])!=0 or float(r["duration"])!=30 or float(r["onset"])!=30*index:
                return [[],[]]
            if r["stage"] in ("N2","REM"):
                events[int(r["stage"]=="REM")].append(index*30*256)
        rng = np.random.default_rng(20261216)
        for e in events:
            rng.shuffle(e)
    else:
        for r in rows:
            if r["trial_type"] not in ("Target","NonTarget"):
                continue
            label = int(r["trial_type"]=="NonTarget")
            i = int(r["sample"])
            check(int(r["value"])==2-label and abs(i-float(r["onset"])*1000)<=.51,"trigger")
            if 0<=i<length:
                events[label].append(i)
        targets = np.array(events[0])
        events[1] = [i for i in events[1] if np.all(abs(i-targets)>=1000)]
    return events


def read_one(task,row,root,bids):
    dataset,_,_,n,hz,width = SPECS[task]
    raw = inside(root,row["admission"]).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    check(not row["admission_sha256"] or row["admission_sha256"]==digest,"report")
    report = json.loads(raw)
    b = report["binding"]
    plan = b["plan"]
    check(report["schema"]=="converterv2-admission/1" and report["scope"]=="training_only_output"
          and plan["relative_path"]==row["relative_path"] and plan["dataset_id"]==dataset,"binding")
    sig = plan["source_signature"]
    check(sig["sfreq"]==hz and sig["kind"]=="continuous","rate")
    events = inside(bids,row["relative_path"].rsplit("_eeg.",1)[0]+"_events.tsv")
    with events.open(encoding="utf-8-sig") as f:
        choices = candidates(task,list(csv.DictReader(f,delimiter="\t")),sig["n_samples"])
    if min(map(len,choices))<n:
        return "clock_or_labels",None
    selected = [[],[]]
    starts = []
    with inside(root,row["output"]).open("rb") as f:
        st = os.fstat(f.fileno())
        check(st.st_size==b["size"]==row["output_bytes"] and
              max(abs(st.st_mtime_ns-t) for t in (row["output_mtime_ns"],b["mtime_ns"]))<=100,"stat")
        with h5py.File(f,"r") as h:
            a = h.attrs
            check(a["schema"]==row["output_schema"]=="converterv2-training/1" and
                  a["sfreq"]==200 and a["unit"]=="uV" and a["complete"],"format")
            spans = []
            for s in report["segments"]:
                if s["status"]!="ACCEPT" or "pre_record_exclusion_status" in s:
                    continue
                if set(NAMES)<=set(names(s["effective_channels"])):
                    spans.append((s["parent_output_start"],s["parent_output_stop"],s))
            if not spans:
                return "channels",None
            cache = {}
            for label,order in enumerate(choices):
                for sample in order:
                    if task=="erp" and any(abs(sample-j)<2000 for j in starts):
                        continue
                    i = math.ceil(sample*200/hz)
                    start = i-(200 if task=="erp" else 0)
                    end = i+width
                    s = next((s for lo,hi,s in spans if lo<=start and hi>=end),None)
                    if s is None:
                        continue
                    key = s["group"]
                    if key not in cache:
                        g = h[key]
                        pos = json.loads(g.attrs["source_position_json"])
                        offset = s["parent_output_start"]
                        check(g.attrs["source_sfreq"]==hz and pos["achieved_output_sfreq"]==200
                              and offset==g.attrs["parent_output_start"] and
                              abs(pos["start_sample_fractional"]-offset*hz/200)<.01,"sample mapping")
                        all_names = names(g["channel_names"].asstr()[:])
                        check(len(all_names)==len(set(all_names)),"ambiguous names")
                        cache[key] = (g["eeg"],[all_names.index(k) for k in NAMES],offset)
                    eeg,picks,offset = cache[key]
                    if not s["output_start"]<=start-offset<end-offset<=s["output_stop"]:
                        continue
                    x = eeg[:,start-offset:end-offset][picks].astype("f4").reshape(19,-1,width).transpose(1,0,2)
                    if not np.isfinite(x).all() or np.abs(x).max()>=100 or np.ptp(x,axis=2).min()<=1e-6:
                        continue
                    starts.append(sample)
                    selected[label].append(x)
                    if len(selected[label])==n:
                        break
    if min(map(len,selected))!=n:
        return "insufficient_windows",None
    return "valid",(np.array(selected),[row["delivery_id"],digest,hashlib.sha256(events.read_bytes()).hexdigest(),starts])


def extract(task,db,root,bids,out):
    dataset,count,train,_,_,_ = SPECS[task]
    with db.open("rb") as f:
        check(hashlib.file_digest(f,"sha256").hexdigest()==db.stem.removeprefix("records-"),"catalog")
    c = sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True)
    c.row_factory = sqlite3.Row
    groups = defaultdict(list)
    for r in c.execute("SELECT * FROM recordings WHERE dataset_id=? ORDER BY delivery_id",(dataset,)):
        groups[r["subject"]].append(r)
    check(len(groups)==count and all(groups),"cohort")
    ids = sorted(groups,key=lambda s:hashlib.sha256((dataset+"/"+s).encode()).digest())
    stats = Counter()
    x,fit,ledger,seen = [],[],[],set()
    for j,s in enumerate(ids):
        for row in groups[s][:4]:
            status,value = read_one(task,row,root.resolve(),(bids/dataset).resolve())
            stats[status]+=1
            if value is None:
                continue
            data,meta = value
            for w in data.reshape(-1,19,data.shape[-1]):
                key = hashlib.sha256(w.tobytes()).digest()
                check(key not in seen,"duplicate")
                seen.add(key)
            x.append(data)
            fit.append(j<train)
            ledger.append([s,*meta])
            break
        print(j+1,sum(fit),len(x)-sum(fit),stats,flush=True)
    (out/"ledger.json").write_text(json.dumps(ledger))
    if x:
        np.savez(out/"pairs.npz",x=x,fit=fit)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task",choices=SPECS)
    for name in ("db","root","bids","out"):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    os.umask(0o077)
    check(not args.out.resolve().is_relative_to(Path(__file__).resolve().parents[1]),"private output")
    args.out.mkdir()
    extract(**vars(args))
