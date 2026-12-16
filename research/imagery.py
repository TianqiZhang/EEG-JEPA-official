"""Paired task and time-control readout on nm000246. See DEV.md."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3

import h5py
import numpy as np
from research.eyes import check, inside, NAMES, encode, features
from research.transfer import scores, interval, EVAL


def events(path, length):
    values = {"left_hand":1,"right_hand":2}
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f,delimiter="\t"))
    last = -6000
    for row in rows:
        if row["trial_type"] not in values:
            continue
        label = values[row["trial_type"]]
        sample = int(row["sample"])
        check(label==int(row["value"]) and float(row["duration"])==4 and
              abs(1000*float(row["onset"])-sample)<.51 and 0<=sample<length,"event clock")
        if sample-last>=6000 and sample>=2000 and sample+4000<=length:
            yield sample,label-1
            last = sample


def read(row,root,source):
    raw = inside(root,row["admission"]).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    check(not row["admission_sha256"] or row["admission_sha256"]==digest,"report")
    report = json.loads(raw)
    b = report["binding"]
    plan = b["plan"]
    check(report["schema"]=="converterv2-admission/1" and report["scope"]=="training_only_output"
          and plan["relative_path"]==row["relative_path"] and plan["dataset_id"]=="nm000246","binding")
    sig = plan["source_signature"]
    check(sig["sfreq"]==1000 and sig["kind"]=="continuous","input")
    event_path = inside(source,row["relative_path"].removesuffix("_eeg.bdf")+"_events.tsv")
    cues = list(events(event_path,sig["n_samples"]))
    pairs = [[],[]]
    with inside(root,row["output"]).open("rb") as file:
        st = os.fstat(file.fileno())
        check(st.st_size==b["size"]==row["output_bytes"] and
              max(abs(st.st_mtime_ns-t) for t in (row["output_mtime_ns"],b["mtime_ns"]))<=100,"changed")
        with h5py.File(file,"r") as h:
            a = h.attrs
            check(a["schema"]==row["output_schema"]=="converterv2-training/1" and
                  a["sfreq"]==200 and a["unit"]=="uV" and a["complete"],"format")
            for seg in report["segments"]:
                if seg["status"]!="ACCEPT" or "pre_record_exclusion_status" in seg:
                    continue
                if not set(NAMES)<=set(c.upper() for c in seg["effective_channels"]):
                    continue
                group = h[seg["group"]]
                pos = json.loads(group.attrs["source_position_json"])
                check(pos["achieved_output_sfreq"]==200 and group.attrs["source_sfreq"]==1000,"time")
                offset = pos["start_sample_fractional"]
                names = [c.upper() for c in group["channel_names"].asstr()[:]]
                check(len(names)==len(set(names)),"channels")
                picks = [names.index(c) for c in NAMES]
                for sample,label in cues:
                    i = math.ceil((sample-offset)/5)
                    if i-400<seg["output_start"] or i+800>seg["output_stop"] or len(pairs[label])>=8:
                        continue
                    w = group["eeg"][:,i-400:i+800][picks].astype("f4")
                    check(w.shape==(19,1200),"short")
                    x = np.stack([w[:,:400],w[:,800:]])
                    if np.isfinite(x).all() and np.abs(x).max()<100 and np.ptp(x,axis=-1).min()>1e-6:
                        pairs[label].append((sample,x))
                if min(map(len,pairs))>=8:
                    break
    if min(map(len,pairs))<8:
        return None
    data = np.array([[x for _,x in p] for p in pairs])
    meta = [row["delivery_id"],digest,hashlib.sha256(event_path.read_bytes()).hexdigest(),
            [[s for s,_ in p] for p in pairs]]
    return data,meta


def extract(db,root,source,out):
    with db.open("rb") as f:
        check(hashlib.file_digest(f,"sha256").hexdigest()==db.stem.removeprefix("records-"),"catalog")
    conn = sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True)
    conn.row_factory = sqlite3.Row
    rows = list(conn.execute("SELECT * FROM recordings WHERE dataset_id='nm000246' ORDER BY delivery_id"))
    ids = sorted({r["subject"] for r in rows},key=lambda s:hashlib.sha256(("mi-v1/"+s).encode()).digest())
    check(len(ids)==51 and all(ids),"cohort")
    seen,ledger,x,fit = set(),[],[],[]
    for j,s in enumerate(ids):
        for row in rows:
            if row["subject"]!=s:
                continue
            pair = read(row,root.resolve(),source.resolve())
            if pair is None:
                continue
            data,meta = pair
            for w in data.reshape(-1,19,400):
                h = hashlib.sha256(w.tobytes()).hexdigest()
                check(h not in seen,"duplicate")
                seen.add(h)
            x.append(data)
            ledger.append([s,*meta])
            fit.append(j<34)
            break
        print(j+1,len(x),sum(fit),flush=True)
    (out/"ledger.json").write_text(json.dumps(ledger))
    np.savez(out/"mi.npz",x=x,fit=fit)


def evaluate(out,models):
    data = np.load(out/"mi.npz")
    fit = data["fit"].repeat(16)
    people = np.arange(len(data["fit"])).repeat(16)
    labels = np.tile(np.repeat([0,1],8),len(data["fit"]))
    for i,name in enumerate(["pre","task"]):
        x = data["x"][:,:,:,i].reshape(-1,19,400)
        ref = None
        for key in ["raw","bands_cov"]+models:
            z = encode(x,key) if isinstance(key,Path) else dict(features(x))[key]
            result = {}
            for n in EVAL["labels_per_class"]:
                row = scores(z,labels,people,fit,n)
                if row is None:
                    continue
                result[str(n)] = float(row["by_person"].mean())
                if n==16:
                    if ref is None and isinstance(key,Path):
                        ref = row["by_person"]
                    if ref is not None:
                        result["ci_vs_first"] = interval((row["by_person"]-ref)[None],.95)["ci"].tolist()
            print(name,key,result,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--extract",nargs=3,type=Path)
    p.add_argument("--models",nargs="+",type=Path)
    args = p.parse_args()
    os.umask(0o077)
    check(not args.out.resolve().is_relative_to(Path(__file__).resolve().parents[1]),"private output")
    if args.extract:
        args.out.mkdir()
        extract(*args.extract,args.out)
    if args.models:
        evaluate(args.out,args.models)
