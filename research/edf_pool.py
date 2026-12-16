"""Private TUEG v2.0.1 engineering pool, one montage, deterministic subject rounds."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import random
import shutil

import mne
import numpy as np

NAMES = ["EEG "+c+"-REF" for c in
         "FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 FZ CZ PZ".split()]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8<<20), b""):
            h.update(block)
    return h.hexdigest()


def eligible(person):
    return int(hashlib.sha256(person.encode()).hexdigest(),16)%10 < 2


def candidates(root):
    groups = defaultdict(list)
    for p in sorted(root.glob("*/*/*/01_tcp_ar/*.edf")):
        person = p.parts[-4]
        if len(person)!=8 or not p.name.startswith(person+"_") or not eligible(person):
            continue
        groups[person].append(p)
    rng = random.Random(20261216)
    keys = sorted(groups)
    rng.shuffle(keys)
    for files in groups.values():
        rng.shuffle(files)
    while keys:
        for k in keys:
            yield groups[k].pop()
        keys = [k for k in keys if groups[k]]


def read(path):
    counts = Counter()
    try:
        with mne.io.read_raw_edf(path,preload=False,verbose="ERROR") as raw:
            if not set(NAMES).issubset(raw.ch_names):
                return Counter(missing=1), []
            if not all(raw._orig_units[c] in ("µV","uV","μV") for c in NAMES):
                return Counter(unit=1), []
            if raw.info["sfreq"]<200 or raw.times[-1]>3600 or len(raw.annotations):
                return Counter(rate_length_or_annotation=1), []
            raw.pick(NAMES)
            raw.load_data(verbose="ERROR")
            raw.resample(200,npad="auto",verbose="ERROR")
            raw.filter(.3,75,verbose="ERROR")
            raw.notch_filter([60],verbose="ERROR")
            data = raw.get_data(units="uV").astype("f4")
            if raw.ch_names!=NAMES:
                raise AssertionError("order")
            trim = 12000 if data.shape[1]>=30000 else 0
            windows = []
            for start in range(trim,data.shape[1]-trim-5999,6000):
                x = data[:,start:start+6000]
                if not np.isfinite(x).all() or np.abs(x).max()>=100 or np.ptp(x,axis=1).min()<=1e-6:
                    counts["quality_windows"] += 1
                    continue
                if not windows:
                    ref = raw.get_data(start=start,stop=start+6000)*1e6
                    np.testing.assert_array_equal(x,ref.astype("f4"))
                windows.append((start,x.reshape(19,30,200).copy()))
            random.Random(path.name).shuffle(windows)
            return counts,windows[:30]
    except (ValueError,OSError,RuntimeError) as e:
        return Counter({"error_"+type(e).__name__:1}),[]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("edf",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--hours",type=int,default=100)
    p.add_argument("--workers",type=int,default=2)
    args = p.parse_args()
    os.umask(0o077)
    out = args.output.resolve()
    n = args.hours*120
    if out.is_relative_to(Path(__file__).resolve().parents[1]) or n<=0:
        raise ValueError("private output and positive duration required")
    out.mkdir()
    if shutil.disk_usage(out).free < n*456000 + (20<<30):
        raise OSError("storage headroom")
    array = out/"train.npy"
    x = np.lib.format.open_memmap(array,"w+",dtype="f4",shape=(n,19,30,200))
    rows, seen, stats = [],set(),Counter()
    files = list(candidates(args.edf))
    print("candidates",len(files),len({p.parts[-4] for p in files}),flush=True)
    with get_context("spawn").Pool(args.workers) as pool, (out/"audit.jsonl").open("x") as f:
        for j,(path,(counts,windows)) in enumerate(zip(files,pool.imap(read,files)),1):
            stats.update(counts)
            person = path.parts[-4]
            record = str(path.relative_to(args.edf))
            keys = []
            for start,w in windows:
                key = hashlib.sha256(w.tobytes()).hexdigest()
                if key in seen:
                    stats["duplicate_windows"] += 1
                    continue
                seen.add(key)
                keys.append((start,key))
                x[len(rows)] = w
                rows.append((person,record,start))
                if len(rows)==n:
                    break
            print(json.dumps([record,counts,keys]),file=f)
            if j%50==0 or len(rows)==n:
                print(j,len(rows),len({r[0] for r in rows}),stats,flush=True)
                f.flush()
            if len(rows)==n:
                break
    x.flush()
    if len(rows)!=n:
        raise ValueError("insufficient eligible records")
    saved = np.load(array,mmap_mode="r")
    if len({hashlib.sha256(w.tobytes()).hexdigest() for w in saved} & seen)!=n:
        raise ValueError("roundtrip")
    spec = dict(format="fixed19-uV-200Hz-30s",split="train",array=array.name,rows=rows,
                audit_sha256=digest(out/"audit.jsonl"),sha256=digest(array),
                source="TUEG-v2.0.1-01_tcp_ar",stats=stats,mne=mne.__version__)
    (out/"manifest.json").write_text(json.dumps(spec))
    print("complete",n,len(set(r[1] for r in rows)),flush=True)


if __name__=="__main__":
    main()
