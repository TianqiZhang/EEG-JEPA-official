"""Private LEMON audit, deterministic pair selection and X1 scoring."""
import csv
import itertools
import json
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

from research import eyes
from research.p01x import p, freeze, students, sha, check, probe, stack

DATA = "nm000179"
DB = "5290cdf61a567dca2873e00d0272bed68d660f79c98c783b07da5ddac29e70a6"


def split_key(s):
    return sha(("p01x-v1/split/"+s).encode()), s


def order(subject, rank):
    def key(i):
        return ((i-1)%2 != rank%2, (i>8) != (rank%4>=2),
                sha(f"p01x-v1/pair/{subject}/{i}".encode()))
    return sorted(range(1,16),key=key)


def choose(subject, rank, good):
    return next((i for i in order(subject,rank) if i in good and i+1 in good),None)


def bounds(first,last,spans):
    a,b = (first*200+2499)//2500+1000, last*200//2500-1000
    options = []
    for j,(lo,hi) in enumerate(spans):
        left,right = max(a,lo),min(b,hi)
        if right-left>=6000:
            options.append((left-right,left,j))
    if options:
        neg,left,j = min(options)
        return j,left+(-neg-6000)//2,-neg


def quality(x):
    if not np.isfinite(x).all():
        return "nonfinite"
    if np.abs(x).max()>=100:
        return "peak"
    if np.ptp(x,axis=1).min()<=1e-6:
        return "flat"
    return "pass"


def markers(f, log):
    tsv = f.with_name(f.name.rsplit("_eeg.",1)[0]+"_events.tsv")
    if not tsv.exists():
        return "missing"
    log["events"] = sha(tsv.read_bytes())
    with tsv.open(encoding="utf-8-sig") as stream:
        events = [e for e in csv.DictReader(stream,delimiter="\t")
                  if e["trial_type"] in ("Stimulus/S200","Stimulus/S210")]
    if len(events)!=480:
        return "count"
    if any(abs(float(e["onset"])*2500-int(e["sample"]))>.51 for e in events):
        return "clock"
    buf = f.with_suffix(".vmrk").read_bytes()
    log["vmrk"] = sha(buf)
    marks = {int(row[2])-1:row[1].replace(" ","") for line in buf.decode(errors="replace").splitlines()
             if line.startswith("Mk") and len(row:=line.split(","))>=4 and row[2].isdigit()}
    mapping = {(e["trial_type"][-3:],e["value"]) for e in events}
    check(len(mapping)==2 and len({v for k,v in mapping})==2 and
          all(marks[int(e["sample"])]=="S"+e["value"] for e in events), "mapping")
    log["map"] = sorted(mapping)
    runs = [(k,[int(e["sample"]) for e in g]) for k,g in
            itertools.groupby(events,lambda e:e["trial_type"][-3:])]
    check([k for k,v in runs]==["210","200"]*8 and
          all(len(v)==30 and np.all(abs(np.diff(v)-5000)<=125) for k,v in runs)
          and np.all(np.diff([int(e["sample"]) for e in events])>0), "blocks")
    return runs


def windows(root, r, runs, log):
    buf = eyes.inside(root,r["admission"]).read_bytes()
    log["report"] = sha(buf)
    report = json.loads(buf)
    b = report["binding"]
    plan = b["plan"]
    path = eyes.inside(root,r["output"])
    st = path.stat()
    check((not r["admission_sha256"] or log["report"]==r["admission_sha256"]) and report["scope"]=="training_only_output"
          and report["schema"]=="converterv2-admission/1" and plan["dataset_id"]==DATA
          and plan["relative_path"]==r["relative_path"] and plan["reference"]=="FCz"
          and plan["source_signature"]["kind"]=="continuous"
          and st.st_size==b["size"]==r["output_bytes"]
          and max(abs(st.st_mtime_ns-t) for t in [r["output_mtime_ns"],b["mtime_ns"]])<=100,"binding")
    blocks = log["blocks"] = {}
    with h5py.File(path,"r") as h:
        a = h.attrs
        check(a["unit"]=="uV" and a["sfreq"]==200 and a["complete"] and
              a["schema"]==r["output_schema"] and a["reference"]=="FCz","format")
        spans,groups = [],[]
        for s in report["segments"]:
            if s["status"]!="ACCEPT" or "pre_record_exclusion_status" in s:
                continue
            if s["output_stop"]-s["output_start"]<6000 or not set(eyes.NAMES)<=set(
                    c.upper() for c in s["effective_channels"]):
                continue
            g = h[s["group"]]
            pos = json.loads(g.attrs["source_position_json"])
            lo,hi = s["parent_output_start"],s["parent_output_stop"]
            check(g.attrs["source_sfreq"]==2500 and pos["achieved_output_sfreq"]==200 and
                  g.attrs["parent_output_start"]==lo and abs(pos["start_sample_fractional"]-lo*12.5)<.01
                  and hi-lo==s["output_stop"]-s["output_start"],"offset")
            names = [c.upper() for c in g["channel_names"].asstr()[:]]
            check(all(names.count(c)==1 for c in eyes.NAMES),"channel")
            spans.append((lo,hi))
            groups.append((g,s,[names.index(c) for c in eyes.NAMES]))
        for i,(label,v) in enumerate(runs,1):
            pick = bounds(v[0],v[-1],spans)
            if not pick:
                blocks[i] = dict(status="coverage")
                continue
            j,start,length = pick
            g,s,picks = groups[j]
            offset = start-spans[j][0]+s["output_start"]
            x = g["eeg"][:,offset:offset+6000][picks].astype("f4")
            check(x.shape==(19,6000),"short")
            blocks[i] = dict(status=quality(x),group=s["group"],offset=offset,
                             start=start,coverage=length,label=label,digest=sha(x.tobytes()))
            yield i,x


def eligible(fit):
    return fit.sum()>=16 and (~fit).sum()>=40


def prepare(private,root,raw):
    db = private/f"records-{DB}.sqlite"
    check(sha(db.read_bytes())==DB,"catalog")
    conn = sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)
    conn.row_factory = sqlite3.Row
    rows = list(conn.execute("select * from recordings where dataset_id=?",(DATA,)))
    rows.sort(key=lambda r:split_key(r["subject"]))
    subjects = {r["subject"] for r in rows}
    check(len(rows)==len(subjects)==215,"people")
    check(not subjects.intersection(r[0] for r in conn.execute(
        "select subject from recordings where dataset_id in ('on004148','on007181','nm000211','nm000246','TUEG')")),"identity review")
    doc = json.loads((root/"eegdash-main"/DATA/"metadata.json").read_bytes())["dataset_doc"]
    check(doc["ingestion_fingerprint"]=="cf49fb32578a5b0984131f635f5b0480d57e0e2240a451ade8e4839765694ce6","version")
    with (raw/DATA/"participants.tsv").open(encoding="utf-8-sig") as f:
        ages = {v["participant_id"]:v["age"] for v in csv.DictReader(f,delimiter="\t")}
    old = {sha(w.tobytes()) for task in p.STATES
           for w in p.dataset(private,task)[0].reshape(-1,19,6000)}
    logs, candidates, hits = [],{},defaultdict(list)
    for n,r in enumerate(rows):
        subject = r["subject"]
        rank = n if n<143 else n-143
        f = eyes.inside(raw/DATA,r["relative_path"])
        check(r["relative_path"].split("/")[0]=="sub-"+subject,"subject")
        log = dict(subject=subject,fit=n<143,delivery=r["delivery_id"],rank=rank,
                   age=ages["sub-"+subject],order=order(subject,rank))
        logs.append(log)
        runs = markers(f,log)
        log["stage"] = runs if isinstance(runs,str) else "pass"
        if isinstance(runs,str):
            continue
        for i,x in windows(root,r,runs,log):
            block = log["blocks"][i]
            hits[block["digest"]].append((n,i))
            if block["status"]=="pass":
                candidates[n,i] = x
        if n%25==0:
            print(n,time.ctime(),flush=True)
    check(Counter(l["stage"] for l in logs)=={"missing":1,"count":7,"clock":7,"pass":200},"funnel")
    for digest,locs in hits.items():
        if digest in old or len({(n,i%2) for n,i in locs})>1:
            for n,i in locs:
                logs[n]["blocks"][i]["status"] = "duplicate"
    pairs,kept = [],[]
    for n,l in enumerate(logs):
        good = {i for i,v in l.get("blocks",{}).items() if v["status"]=="pass"}
        i = choose(l["subject"],l["rank"],good)
        l["selected"] = i
        if i:
            kept.append(l)
            pairs.extend(candidates[n,k] for k in (i+i%2,i+1-i%2))
    for fold in (True,False):
        group = [l for l in logs if l["fit"]==fold]
        print(fold,Counter(l["stage"] for l in group),Counter(
            v["status"] for l in group for v in l.get("blocks",{}).values()),
            Counter((l["selected"]>8,l["selected"]%2) for l in group if l["selected"]),
            Counter(l["age"] for l in group),flush=True)
    fit = np.array([l["fit"] for l in kept],bool)
    ids = p.designs("eyes",fit)
    if fit.sum() in (16,64):
        ids[str(fit.sum())] = ids.pop("all")
    manifest = dict(db=DB,logs=logs,indices={k:v.tolist() for k,v in ids.items()})
    out = freeze(private,"x1",manifest)
    if eligible(fit):
        np.savez(out/"pairs.npz",x=np.stack(pairs),fit=fit,
                 closed=np.array([l["selected"]%2==1 for l in kept]),**ids)
        return out,fit,ids
    print("below gate",flush=True)


if __name__=="__main__":
    os.umask(0o077)
    start = time.monotonic()
    prepare(*(Path(s).resolve() for s in sys.argv[1:]))
    print("seconds",time.monotonic()-start)
