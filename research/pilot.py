"""Check a private TUEG snapshot and pack a small engineering sample."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3

import h5py
import numpy as np

CHANNELS = "FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 FZ CZ PZ".split()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def inside(root, name):
    path = (root / name).resolve(strict=True)
    check(path.is_relative_to(root), "outside delivery")
    return path


def group(row):
    parts = row["relative_path"].split("/")
    check(len(parts) == 6 and len(parts[2]) == 8 and
          parts[-1].startswith(parts[2] + "_"), "ambiguous subject")
    return parts[2]


def read(root, row):
    raw = inside(root, row["admission"]).read_bytes()
    check(row["admission_sha256"] is None or hashlib.sha256(raw).hexdigest() == row["admission_sha256"], "admission")
    report = json.loads(raw)
    binding = report["binding"]
    plan = binding["plan"]
    scope = {"converterv2-training/1": "training_only_output",
             "converterv2-signal/1": "quality_annotated_output"}
    check(report["schema"] == "converterv2-admission/1" and
          report["scope"] == scope[row["output_schema"]] and
          plan["dataset_id"] == row["dataset_id"] == "TUEG" and
          plan["relative_path"] == row["relative_path"], "binding")
    required = ["EEG " + name + "-REF" for name in CHANNELS]
    with inside(root, row["output"]).open("rb") as f:
        st = os.fstat(f.fileno())
        check(st.st_size == binding["size"] == row["output_bytes"] and
              max(abs(st.st_mtime_ns - t) for t in
                  [binding["mtime_ns"], row["output_mtime_ns"]]) <= 100, "changed")
        with h5py.File(f, "r") as h:
            a = h.attrs
            check(a["schema"] == row["output_schema"] and a["sfreq"] == 200
                  and a["unit"] == "uV" and a["complete"], "format")
            for s in report["segments"]:
                i = s["output_start"]
                if (s["status"] != "ACCEPT" or "pre_record_exclusion_status" in s
                        or s["output_stop"] < i + 6000
                        or not set(required).issubset(s["effective_channels"])):
                    continue
                g = h[s["group"]]
                names = g["channel_names"].asstr()[:].tolist()
                check(len(names) == len(set(names)), "duplicate channel")
                data = g["eeg"]
                x = data[:, i:i+6000][[names.index(c) for c in required]].astype("f4")
                check(x.shape == (19, 6000), "short")
                if not (np.isfinite(x).all() and np.ptp(x, axis=1).min() > 0
                        and np.abs(x).max() < 2000):
                    continue
                x = x.reshape(19, 30, 200)
                for j, c in enumerate(required):
                    np.testing.assert_array_equal(x[j].ravel(),
                        data[names.index(c), i:i+6000].astype("f4"))
                return x, dict(admission_sha256=hashlib.sha256(raw).hexdigest(), start=i, group=s["group"], ref=str(a["reference"]),
                               filters=[str(g.attrs[k]) for k in
                                        ("applied_highpass_hz", "applied_lowpass_hz")])
    return None, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("snapshot", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    out = args.output.resolve()
    check(not out.is_relative_to(Path(__file__).resolve().parents[1]), "private only")
    out.mkdir()
    with args.snapshot.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    check(digest == args.snapshot.stem.removeprefix("records-"), "snapshot")
    db = sqlite3.connect(args.snapshot.resolve().as_uri()+"?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    rows = list(db.execute("SELECT * FROM recordings WHERE source='tu-main' AND "
                           "dataset_id='TUEG' ORDER BY delivery_id"))
    ids = {group(r) for r in rows}
    print(len(rows), len(ids), sum(r['subject'] is None for r in rows), flush=True)
    random.Random(7).shuffle(rows)
    seen, hashes, windows, ledger = set(), set(), [], []
    excluded = 0
    for r in rows:
        sid = group(r)
        if (sid in seen or int(hashlib.sha256(sid.encode()).hexdigest(), 16) % 10 < 2
                or "/01_tcp_ar/" not in r["relative_path"] or r["selected_channels"] != 19):
            continue
        x, info = read(args.root.resolve(), r)
        if x is None:
            excluded += 1
            continue
        key = hashlib.sha256(x.tobytes()).hexdigest()
        check(key not in hashes, "duplicate")
        hashes.add(key)
        seen.add(sid)
        windows.append(x)
        ledger.append(dict(**info, delivery=r["delivery_id"], sha256=key, subject=sid))
        if len(windows) == 24:
            break
    check(len(windows) == 24, "insufficient")
    (out/"ledger.json").write_text(json.dumps(dict(snapshot=digest, windows=ledger)))
    np.save(out/"pilot.npy", windows)
    print(len(seen), excluded, np.max(np.abs(windows)),
          {(v["ref"], tuple(v["filters"])) for v in ledger})


if __name__ == "__main__":
    main()
