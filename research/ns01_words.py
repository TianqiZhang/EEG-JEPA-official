"""BrainVision marker verification for NS01-V."""
from collections import Counter
import csv
import json

import numpy as np

from research.scales import names,NAMES,inside
from research.p01 import sha,check


def car(x):
    return (x.astype(float)-x.mean(axis=1,keepdims=True,dtype=float)).astype("f4")


def inspect_words(row,root,bids):
    path = inside(bids,row["relative_path"])
    buf = inside(root,row["admission"]).read_bytes()
    a = json.loads(buf)
    b = a["binding"]
    p = b["plan"]
    sig = p["source_signature"]
    check(p["relative_path"]==row["relative_path"] and p["dataset_id"]=="on007172"
          and a["scope"]=="training_only_output" and sig["kind"]=="continuous"
          and (not row["admission_sha256"] or sha(buf)==row["admission_sha256"]),"binding")
    if sig["sfreq"]!=500:
        return {"reason":"rate"}
    check(p["reference"]=="n/a","reference")
    event = path.with_name(path.name.rsplit("_eeg.",1)[0]+"_events.tsv")
    vmrk = path.with_suffix(".vmrk").read_bytes()
    codes = ("13","14","23","24")
    marks = Counter()
    for line in vmrk.decode(errors="replace").splitlines():
        if line.startswith("Mk"):
            fields = line.split(",")
            v = fields[1].replace(" ","").removeprefix("S")
            if v in codes:
                marks[int(fields[2])-1,v]+=1
    with event.open(encoding="utf-8-sig") as f:
        ev = list(csv.DictReader(f,delimiter="\t"))
    other = [int(e["sample"]) for e in ev if e["value"] not in codes]
    words = [e for e in ev if e["value"] in codes]
    check(all(abs(float(e["onset"])*500-int(e["sample"]))<.01 for e in words)
          and marks==Counter((int(e["sample"]),e["value"]) for e in words)
          and set(marks.values())=={2},"clock")
    order = sorted(marks)
    times = [t for t,v in order]
    hands = "".join(v[0] for t,v in order)
    seq = "".join("N" if v[1]=="3" else "S" for t,v in order)
    check(len(set(times))==160 and hands in ("1"*80+"2"*80,"2"*80+"1"*80)
          and seq.count("N")==32,"design")
    spans = [s for s in a["segments"] if s["status"]=="ACCEPT"
             and "pre_record_exclusion_status" not in s and set(NAMES)<=set(names(s["effective_channels"]))]
    picked = []
    for k in "NS":
        for i,t in enumerate(times):
            if i%80 in (0,79) or seq[i]!=k or seq[i-1]!="S":
                continue
            if not 625<=t-times[i-1]<=1250 or times[i+1]-t<500:
                continue
            y = (t*2+4)//5
            j = next((j for j,s in enumerate(spans) if s["parent_output_start"]<=y-200
                      and y+200<=s["parent_output_stop"]),None)
            if j is not None and all(abs(y-u)>=400 for _,u,_ in picked):
                picked.append((i,y,j))
    candidates = []
    for i,y,j in sorted(picked):
        if i%80<2 or seq[i-2:i]!="SS" or not 625<=times[i-1]-times[i-2]<=1250:
            continue
        if any(abs(u-times[i])<=505 for u in other):
            continue
        candidates.append(dict(i=i,y=y,j=j,label=int(seq[i]=="N"),block=i//80,
                               pos=i%80/80,dt=(times[i]-times[i-1])/500,
                               dt2=(times[i-1]-times[i-2])/500))
    return dict(seq=seq,candidates=candidates,spans=spans,report=sha(buf),hand=hands[0],
                events=sha(event.read_bytes()),vmrk=sha(vmrk),size=b["size"],mtime=b["mtime_ns"])
