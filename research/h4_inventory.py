"""Local feasibility bound on long paradigms. Reads admission JSON only."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sqlite3

from research.scales import names,NAMES,inside,check

QUERY = """
SELECT * FROM recordings WHERE selected_channels>=19 AND
(dataset_id NOT IN ('on007827','on004602','on004148','nm000246','nm000211','on007181'))
AND (primary_class='sleep' OR lower(task) LIKE '%driv%' OR lower(task)='sleep')
ORDER BY delivery_id
"""


def bound(report):
    if report["binding"]["plan"]["source_signature"]["kind"]!="continuous":
        return 0
    count = 0
    for segment in report["segments"]:
        if segment["status"]!="ACCEPT" or "pre_record_exclusion_status" in segment:
            continue
        labels = names(segment["effective_channels"])
        if all(labels.count(c)==1 for c in NAMES):
            length = segment["output_stop"]-segment["output_start"]
            check(length>=0,"segment")
            count += length//6000
    return count


def read(root,row):
    raw = inside(root,row["admission"]).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    check(not row["admission_sha256"] or row["admission_sha256"]==digest,"report")
    report = json.loads(raw)
    b = report["binding"]
    plan = b["plan"]
    scope = {"converterv2-training/1":"training_only_output",
             "converterv2-signal/1":"quality_annotated_output"}
    check(report["schema"]=="converterv2-admission/1" and
          report["scope"]==scope[row["output_schema"]] and
          plan["relative_path"]==row["relative_path"] and
          plan["dataset_id"]==row["dataset_id"] and b["size"]==row["output_bytes"],"binding")
    return bound(report),digest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("db",type=Path)
    p.add_argument("datasets",type=Path)
    args = p.parse_args()
    db = sqlite3.connect(args.db.resolve().as_uri()+"?mode=ro",uri=True)
    db.row_factory = sqlite3.Row
    rows = list(db.execute(QUERY))
    root = args.datasets.resolve()
    counts = defaultdict(Counter)
    sig = hashlib.sha256()
    with ThreadPoolExecutor(4) as pool:
        for row,(n,digest) in zip(rows,pool.map(lambda row:read(root,row),rows)):
            sig.update(bytes.fromhex(digest))
            counts[row["dataset_id"]].update(records=1,eligible=int(n>0),windows=n)
    print(json.dumps(dict(counts),sort_keys=True))
    print(len(rows),sum(c["windows"] for c in counts.values()),sig.hexdigest())


if __name__=="__main__":
    main()
