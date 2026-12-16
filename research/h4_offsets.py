"""Diagnostic only. Fixed 32 windows per driving source after seeing the QC shortfall."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import h5py
import numpy as np
from scipy.signal import butter,sosfiltfilt

from research.h4_quality import inside,check,names,NAMES,quality


def variants(x):
    y = x.astype("f8")
    band = butter(4,[.3,75],btype="bandpass",fs=200,output="sos")
    z = sosfiltfilt(band,y)
    return [y,y-y.mean(1,keepdims=True),y-y.mean(0,keepdims=True),
            z,z-z.mean(0,keepdims=True)]


def get(root,row,record,index):
    raw = inside(root,row["admission"]).read_bytes()
    check(hashlib.sha256(raw).hexdigest()==record["digest"],"report")
    for s in json.loads(raw)["segments"]:
        if s["status"]!="ACCEPT" or "pre_record_exclusion_status" in s:
            continue
        labels = names(s["effective_channels"])
        if not all(labels.count(c)==1 for c in NAMES):
            continue
        n = (s["output_stop"]-s["output_start"])//6000
        if index>=n:
            index -= n
            continue
        i = s["output_start"]+6000*index
        with inside(root,row["output"]).open("rb") as f,h5py.File(f,"r") as h:
            g = h[s["group"]]
            labels = names(g["channel_names"].asstr()[:])
            picks = [labels.index(c) for c in NAMES]
            return g["eeg"][:,i:i+6000][picks].astype("f4")
    raise ValueError("missing index")


def main(db,root,cache):
    pool = defaultdict(list)
    conn = sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True)
    conn.row_factory = sqlite3.Row
    for path in cache.glob("*.json"):
        r = json.loads(path.read_text())
        for i in range(r["n"]):
            key = hashlib.sha256(f"offset-v1/{r['id']}/{i}".encode()).digest()
            pool[r["dataset"]].append((key,r,i))
    for d in sorted(pool):
        stats = []
        for _,r,i in sorted(pool[d])[:32]:
            row = conn.execute("SELECT * FROM recordings WHERE delivery_id=?",(r["id"],)).fetchone()
            check(row["dataset_id"]==d and "driv" in row["task"].lower(),"scope")
            x = get(root.resolve(),row,r,i)
            check(quality(x)==r["windows"][i],"replay")
            stats.append([len(quality(a))==64 for a in variants(x)])
        print(d,len(stats),*np.sum(stats,axis=0),flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
