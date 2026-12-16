"""Stream local candidate driving windows. Keep only private digests and counts."""
from collections import Counter
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import h5py
import numpy as np

from research.h4_inventory import QUERY,read,inside,check,names,NAMES


def quality(x):
    check(x.shape==(19,6000),"window")
    if not np.isfinite(x).all():
        return "invalid"
    if np.ptp(x,axis=1).min()<=1e-6:
        return "flat"
    if np.abs(x).max()>=100:
        return "peak"
    return hashlib.sha256(x.astype("<f4").tobytes()).hexdigest()


def scan(root,row):
    n,digest = read(root,row)
    result = dict(id=row["delivery_id"],dataset=row["dataset_id"],digest=digest,n=n,windows=[])
    if not n:
        return result
    raw = inside(root,row["admission"]).read_bytes()
    check(hashlib.sha256(raw).hexdigest()==digest,"changed")
    report = json.loads(raw)
    with inside(root,row["output"]).open("rb") as f:
        st = os.fstat(f.fileno())
        check(st.st_size==row["output_bytes"] and
              max(abs(st.st_mtime_ns-t) for t in
                  [row["output_mtime_ns"],report["binding"]["mtime_ns"]])<=100,"stat")
        with h5py.File(f,"r") as h:
            a = h.attrs
            check(a["unit"]=="uV" and a["sfreq"]==200 and a["complete"] and
                  a["schema"]==row["output_schema"],"format")
            result["reference"] = str(a.get("reference","unknown"))
            for s in report["segments"]:
                if s["status"]!="ACCEPT" or "pre_record_exclusion_status" in s:
                    continue
                labels = names(s["effective_channels"])
                if not all(labels.count(c)==1 for c in NAMES):
                    continue
                start,end = s["output_start"],s["output_stop"]
                if end-start<6000:
                    continue
                g = h[s["group"]]
                labels = names(g["channel_names"].asstr()[:])
                check(all(labels.count(c)==1 for c in NAMES),"channels")
                picks = [labels.index(c) for c in NAMES]
                for i in range(start,end-5999,6000):
                    x = g["eeg"][:,i:i+6000][picks].astype("f4")
                    result["windows"].append(quality(x))
    check(len(result["windows"])==n,"count")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("db",type=Path)
    p.add_argument("datasets",type=Path)
    p.add_argument("private",type=Path)
    args = p.parse_args()
    os.umask(0o077)
    out = args.private.resolve()
    check(not out.is_relative_to(Path(__file__).resolve().parents[1]),"private only")
    out.mkdir(exist_ok=True)
    db = sqlite3.connect(args.db.resolve().as_uri()+"?mode=ro",uri=True)
    db.row_factory = sqlite3.Row
    root = args.datasets.resolve()
    rows = [r for r in db.execute(QUERY) if "driv" in (r["task"] or "").lower()]
    seen = set()
    counts = Counter()
    for i,row in enumerate(rows,1):
        path = out/(str(row["delivery_id"])+".json")
        if path.exists():
            result = json.loads(path.read_text())
            check(result["digest"]==read(root,row)[1],"cache")
        else:
            result = scan(root,row)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result))
            tmp.replace(path)
        for v in result["windows"]:
            if len(v)==64:
                counts["duplicate" if v in seen else "pass"] += 1
                seen.add(v)
            else:
                counts[v] += 1
        if i%25==0 or i==len(rows):
            print(i,len(rows),dict(counts),flush=True)


if __name__=="__main__":
    main()
