"""Offline checks on the deidentified P01 tables, no private data required."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"research"
SEEDS = (42,137,3072)


def read(name):
    with (ROOT/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def same(a,b):
    np.testing.assert_allclose(a,b,atol=3e-9,rtol=0)


def test_classification():
    rows = read("p01_classification.csv")
    indexed = {(r["table"],r["task"],r["budget"],r["contrast"]):r for r in rows}
    assert len(indexed)==len(rows)==36  # 2 A, 23 B, 8 C, 3 D
    for r in rows:
        means = np.array([[float(r[f"{key}_{s}"]) for s in SEEDS]
                          for key in ("start","end","delta")])
        same(means[1]-means[0],means[2])
        same(means.mean(1),[float(r[k]) for k in ("start","end","delta")])
        loo = (means[2].sum()-means[2])/2
        same([loo.min(),loo.max()],[float(r["drop_seed_min"]),float(r["drop_seed_max"])])
        assert int(r["draws"])==(1 if r["budget"]=="all" else 20)
        assert float(r["low"])<=float(r["high"])
    table = (ROOT/"SCREEN_RESULTS.md").read_text()
    for s in SEEDS:
        cells = [float(indexed["B",t,"16","mean"][f"end_{s}"])
                 for t in ("eyes","mi","erp","sleep")]
        # Nine-decimal serialization can round an exact decimal tie differently.
        old = next(l for l in table.splitlines() if l.startswith(f"| {s}-A |"))
        np.testing.assert_allclose(cells,[float(v) for v in old.split("|")[2:6]],atol=.005000001,rtol=0)
    for task in ("eyes","sleep"):
        a = indexed["A",task,"16","mean"]
        b = indexed["B",task,"16","mean"]
        assert dict(a,table="B")==b
        for suffix in ("", "_42","_137","_3072"):
            k = "delta"+suffix
            c = {v:float(indexed["C",task,"16",v][k]) for v in ("std","U0","U4000","I")}
            same(c["I"],c["std"]-float(a[k]))
            same(c["I"],c["U4000"]-c["U0"])


def test_signals():
    rows = read("p01_signals.csv")
    z = {(r["task"],r["target"],r["metric"]):r for r in rows}
    assert len(z)==len(rows)==28
    for r in rows:
        same(float(r["r2_or_difference"]),np.mean([float(r[f"seed_{s}"]) for s in SEEDS]))
        assert float(r["low"])<=float(r["high"])
        assert all(0<=int(r[k])<19 for k in ("masked","max_masked_boot","max_masked_leave"))
    for task in ("eyes","sleep"):
        for col in ["r2_or_difference",*[f"seed_{s}" for s in SEEDS]]:
            for target in ("alpha","change"):
                q = {m:float(row[col]) for (t,k,m),row in z.items() if t==task and k==target}
                same(q["mean_G"],q["mean4000"]-q["mean0"])
                if target=="change":
                    same(q["time_G"],q["time4000"]-q["time0"])
                    for suffix in ("0","4000","_G"):
                        same(q["time_minus_mean"+suffix],q["time"+suffix]-q["mean"+suffix])
