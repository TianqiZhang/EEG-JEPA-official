"""Memory-mapped train-only pool. Manifest prepared after independent split audit."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


class Pool:
    def __init__(self, manifest: Path, minimum_hours):
        raw = manifest.read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        spec = json.loads(raw)
        if (spec["split"] != "train" or spec["format"] != "fixed19-uV-200Hz-30s"
                or not spec["audit_sha256"] or len(bytes.fromhex(spec["audit_sha256"])) != 32):
            raise ValueError("expected audited fixed19 train split")
        path = manifest.parent/spec["array"]
        with path.open("rb") as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(8 << 20), b""):
                digest.update(chunk)
            if digest.hexdigest()!=spec["sha256"]:
                raise ValueError("changed array")
        self.data = np.load(path,mmap_mode="r")
        if (self.data.shape != (len(spec["rows"]),19,30,200) or self.data.dtype!=np.float32
                or len(self.data)<minimum_hours*120):
            raise ValueError("invalid pool shape or duration")
        groups = {}
        seen = set()
        records = {}
        for i,(person,record,start) in enumerate(spec["rows"]):
            if not person or not record or type(start)!=int or start<0:
                raise ValueError("unknown identity or invalid offset")
            if records.setdefault(record,person)!=person:
                raise ValueError("ambiguous owner")
            if (record,start) in seen:
                raise ValueError("duplicate")
            seen.add((record,start))
            groups.setdefault(person,{}).setdefault(record,[]).append(i)
        for (a,i),(b,j) in zip(sorted(seen),sorted(seen)[1:]):
            if a==b and j-i<6000:
                raise ValueError("overlap")
        self.groups = [list(records.values()) for records in groups.values()]
        self.people = {}
        for person,group in enumerate(self.groups):
            for record in group:
                for i in record:
                    self.people[i] = person

    def sample(self, seed, batch):
        if len(self.groups)<batch:
            raise ValueError("fewer independent groups than batch")
        rng = np.random.default_rng(seed)
        rows = []
        for i in rng.choice(len(self.groups),batch,replace=False):
            group = self.groups[i]
            record = group[rng.integers(len(group))]
            rows.append(record[rng.integers(len(record))])
        data = self.data[rows]
        if not np.isfinite(data).all():
            raise ValueError("nonfinite input")
        return torch.tensor(rows),torch.from_numpy(data)
