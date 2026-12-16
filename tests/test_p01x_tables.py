"""Independent consistency checks on public summaries, without torch or EEG."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"research"
SEEDS = (42,137,3072)


def read(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def same(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=4e-9)


def values(row):
    return np.array([[float(row[k+s]) for k in ("start","end","delta")]
                     for s in ("","_42","_137","_3072")])


def validate(rows):
    for row in rows:
        v = values(row)
        same(v[:,1]-v[:,0],v[:,2])
        same(v[1:].mean(0),v[0])
        drop = (v[1:,2].sum()-v[1:,2])/2
        same([drop.min(),drop.max()],[float(row[f"drop_seed_{k}"]) for k in ("min","max")])
        assert float(row["low"])<=float(row["high"])
        assert all(float(row[f"p10_{s}"])<=float(row[f"p90_{s}"]) for s in SEEDS)


def test_duration():
    rows = read("p01x_x2.csv")
    validate(rows)
    old = read("p01_classification.csv")
    for task,n in [("eyes",13),("sleep",16)]:
        group = [r for r in rows if r["task"]==task]
        d = {r["contrast"]:values(r) for r in group}
        assert len(d)==len(group)==36
        assert all(int(r["test_people"])==n and int(r["draws"])==20 for r in group)
        ref = next(r for r in old if r["table"]=="A" and r["task"]==task)
        joint = next(r for r in group if r["contrast"]=="J")
        for k in ref:
            if k not in ("table","contrast","task"):
                same(float(ref[k]),float(joint[k]))
        same(d["P7"],d["S"])
        same(d["position_avg"],np.mean([d[f"P{i}"] for i in range(15)],0))
        for row in group:
            if row["table"]=="contrast":
                a,b = row["contrast"].split("-")
                same(d[a]-d[b],d[row["contrast"]])
        same(d["cov_S_M"][:,2]+d["cov_M_J"][:,2],d["cov_S_J"][:,2])


def test_lemon():
    rows = read("p01x_x1.csv")
    assert [r["fold"] for r in rows]==["fit","test"]
    for key,total in zip(("people","events","complete","clock","paired"),(215,214,207,200,63)):
        assert sum(int(r[key]) for r in rows)==total
    for r in rows:
        for name in ("open","closed"):
            assert sum(int(v) for k,v in r.items() if k.startswith(name+"_"))==8*int(r["clock"])
        assert sum(int(v) for k,v in r.items() if k.startswith(("early_","late_")))==int(r["paired"])
        assert int(r["paired"])<=int(r["both"])<=int(r["any_window"])<=int(r["clock"])
    assert int(rows[1]["paired"])<40
