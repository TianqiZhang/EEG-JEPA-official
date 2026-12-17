"""Public NS01 summaries, no private data required."""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]/"research"


def read(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


def same(a,b):
    np.testing.assert_allclose(a,b,atol=4e-9,rtol=0)


def validate(name):
    result = {}
    for r in read(name):
        k = r["budget"],r["contrast"]
        assert k not in result
        a = np.array([[float(r[key+s]) for key in ("start","end","delta")]
                      for s in ("","_42","_137","_3072")])
        same(a[:,1]-a[:,0],a[:,2])
        same(a[1:].mean(0),a[0])
        drop = (a[1:,2].sum()-a[1:,2])/2
        same([drop.min(),drop.max()],[float(r[k]) for k in ("drop_seed_min","drop_seed_max")])
        assert int(r["draws"])==(1 if r["budget"]=="all" else 20)
        assert float(r["low"])<=float(r["high"])
        result[k] = a
    for (budget,label),a in result.items():
        if "-" in label and label!="flat-mean":
            left,right = label.split("-")
            same(a[:,2],result[budget,left][:,1]-result[budget,right][:,1])
    return result


def test_sleep():
    data = validate("ns01_sleep.csv")
    assert len(data)==48
    for b in ("4","16","64","all"):
        same(data[b,"FF"],data[b,"F1"])
    old = {r["metric"]:r for r in read("p01y_metrics.csv") if r["task"]=="sleep"}
    for label,key,col in [("F1","unit_bandM","end"),("Z0","unit_modelM","start"),("Z4","unit_modelM","end")]:
        same(data["16",label][:,1],[float(old[key][col+s]) for s in ("","_42","_137","_3072")])


def test_words():
    a = validate("ns01_control.csv")
    d = validate("ns01_event.csv")
    same(a["16","post"],d["16","F1"])
    for b in ("4","16","64","all"):
        same(d[b,"FF"],d[b,"F1"])
        same(d[b,"flat-mean"][:,2],d[b,"flatZ4-flatZ0"][:,2]-d[b,"meanZ4-meanZ0"][:,2])
        assert all(int(r["test_people"])==26 for r in read("ns01_event.csv"))
    for row in read("ns01_null.csv"):
        same(float(row["observed"]),a["16",row["feature"]][0,1])
        assert 0<float(row["p"])<=1
    for row in read("ns01_admission.csv"):
        assert int(row["windows"])==int(row["passed"])+int(row["peak"])
        assert int(row["selected"])<=int(row["people"])
