"""Build a nested, disjoint-source extension from existing private LaBraM float shards."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

import numpy as np

from research.edf_pool import digest
from research.eyes import NAMES
from research.pool import Pool

EXPECTED = "3b91c124a2e876475e7c8c6d492ac1aa8938d223ddc81bbb177bec80759f013b"
ALLOWED = {
    "on008302":{"memory","video"}, "nm000228":{"delong","control"},
    "on006866":{"EmotionProcessingandRegulationtask"}, "on004166":{"WM"},
    "on007012":{"categorisation"}, "on006979":{"visualworkingmemorytask"},
    "on004279":{"sentences"}, "on005021":{"tiltillusion"}, "on006897":{"eegsvr"},
    "on004120":{"DriveWithSpeedChange"}, "on004033":{"act","pas"},
    "on004796":{"sternberg"}, "on007172":{"houses","faces","emotions","words"},
    "on004388":{"median","tibial","alternating"}, "on005114":{"DPX"},
    "on006110":{"series"}, "on004502":{"attexp"}, "on005089":{"competition"},
}


def channels(path):
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(getattr(t,"id",None)=="standard_1020" for t in node.targets):
            return dict(enumerate([s.upper() for s in ast.literal_eval(node.value)],1))
    raise ValueError("missing channel map")


def select(r,lookup):
    match = re.search(r"/files/((?:nm|on)\d{6})/sub-([^/]+)/.*_task-([^_.]+)",r["path"])
    if not match:
        return
    key,person,task = match.groups()
    if task not in ALLOWED.get(key,set()) or r["count"]<30:
        return
    names = [lookup[i] for i in r["ids"]]
    if len(set(names))!=len(names) or not set(NAMES)<=set(names):
        return
    if not re.fullmatch("[0-9a-f]{64}",r["source_sha256"]):
        raise ValueError("unbound source")
    return key,key+"/"+person,[names.index(c) for c in NAMES]


def build(pool100,root,vocab,out):
    if digest(root/"manifest.json")!=EXPECTED:
        raise ValueError("wrong snapshot")
    old = Pool(pool100,100)
    base = json.loads(pool100.read_bytes())
    if len(old.data)!=12000 or digest(pool100.parent/"audit.jsonl")!=base["audit_sha256"]:
        raise ValueError("base audit")
    lookup = channels(vocab)
    seen = {hashlib.sha256(w.tobytes()).digest() for w in old.data}
    if len(seen)!=12000:
        raise ValueError("duplicate base")
    if shutil.disk_usage(out.parent).free < 100<<30:
        raise OSError("insufficient disk headroom")
    out.mkdir()
    counts,stats = Counter(),Counter()
    records = defaultdict(list)
    for stem in json.loads((root/"manifest.json").read_bytes())["shards"]:
        meta = json.loads((root/(stem+".json")).read_bytes())
        offset = 0
        for r in meta["rows"]:
            c = len(r["ids"])
            n = (r["count"]-1+max(1,round(256/c)))*200
            match = select(r,lookup)
            if match:
                key,person,picks = match
                rid = r["source_sha256"]+"/"+str(r["group"])
                records[stem].append((key,person,rid,r["start"],offset,c,n,picks,r["count"]))
            offset+=4*c*n
        if offset!=meta["bytes"]:
            raise ValueError("offset mismatch")
    print("candidate shards",len(records),flush=True)
    staging = out/"accepted.f32"
    accepted = []
    with staging.open("xb") as file, (out/"audit.jsonl").open("x") as audit:
        for j,(stem,candidates) in enumerate(records.items()):
            path = root/(stem+".f32")
            info = json.loads((root/(stem+".json")).read_bytes())
            if path.stat().st_size!=info["bytes"] or digest(path)!=info["sha256"]:
                raise ValueError("changed shard")
            for key,person,rid,origin,offset,c,n,picks,count in candidates:
                block = np.memmap(path,dtype="<f4",mode="r",offset=offset,shape=(c,n))
                for start in range(0,(count//30)*6000,6000):
                    x = block[picks,start:start+6000].copy()
                    if not np.isfinite(x).all() or np.abs(x).max()>=100 or np.ptp(x,axis=1).min()<=1e-6:
                        stats["quality"]+=1
                        continue
                    h = hashlib.sha256(x.tobytes()).digest()
                    if h in seen:
                        stats["exact"]+=1
                        continue
                    seen.add(h)
                    accepted.append((person,rid,origin+start,len(accepted),h))
                    x.tofile(file)
                    print(json.dumps([stem,offset,start,person,rid,origin+start,h.hex()]),file=audit)
                    counts[key]+=1
            if j%100==0:
                print(j,len(accepted),stats,flush=True)
    # Conservative overlap exclusion across shards; never concatenate adjacent rows.
    end,owners = {},{}
    valid = []
    for p,r,s,i,h in sorted(accepted,key=lambda t:(t[1],t[2])):
        if owners.setdefault(r,p)!=p:
            raise ValueError("ambiguous identity")
        if s<end.get(r,0):
            stats["overlap"]+=1
            continue
        valid.append((p,r,s,i,h))
        end[r] = s+6000
    print("eligible",len(valid),stats,counts,flush=True)
    total = min(60000,12000+len(valid))
    if total<=12000:
        raise ValueError("empty")
    rng = np.random.default_rng(20261216)
    rng.shuffle(valid)
    source = np.memmap(staging,dtype="<f4",mode="r",shape=(len(accepted),19,30,200))
    path = out/"train.npy"
    x = np.lib.format.open_memmap(path,"w+",dtype="f4",shape=(total,19,30,200))
    x[:12000] = old.data
    rows = base["rows"]
    for k,(p,r,s,i,h) in enumerate(valid[:total-12000],12000):
        x[k] = source[i]
        rows.append([p,r,s])
    x.flush()
    saved = np.load(path,mmap_mode="r")
    if not np.array_equal(saved[:12000],old.data) or any(
        hashlib.sha256(saved[k].tobytes()).digest()!=v[4] for k,v in enumerate(valid[:total-12000],12000)):
        raise ValueError("roundtrip")
    spec = dict(split="train",format=base["format"],array=path.name,rows=rows,
                sha256=digest(path),audit_sha256=digest(out/"audit.jsonl"),
                base_digest=old.digest,vocabulary=digest(vocab),source=EXPECTED,exclusions=stats)
    target = out/"manifest.json"
    target.write_text(json.dumps(spec))
    pool = Pool(target,100)
    print("complete",len(pool.data),len(pool.groups),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("pool100","root","vocab","out"):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    os.umask(0o077)
    if args.out.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("private output only")
    build(**vars(args))
