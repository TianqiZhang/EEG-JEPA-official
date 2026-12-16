"""Audit public Y tables with only NumPy and the standard library."""
import csv
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]/"research"


def rows(name):
    with (BASE/name).open() as f:
        return list(csv.DictReader(f))


def same(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=5e-9)


def table(name,task):
    result = {}
    for r in rows("p01y_"+name+".csv"):
        if r["task"]!=task:
            continue
        v = np.array([[float(r[k+s]) for k in ("start","end","delta")]
                      for s in ("","_42","_137","_3072")])
        same(v[:,1]-v[:,0],v[:,2])
        same(v[1:].mean(0),v[0])
        loo = (v[1:,2].sum()-v[1:,2])/2
        same([loo.min(),loo.max()],[float(r["drop_seed_min"]),float(r["drop_seed_max"])])
        assert r["metric"] not in result and float(r["low"])<=float(r["high"])
        assert int(r["people"])==(16 if task=="sleep" else 13)
        result[r["metric"]] = v
    return result


def test_paths():
    for task in ("sleep","eyes"):
        d = table("metrics",task)
        assert len(d)==199
        for row in rows("p01x_x2.csv"):
            if row["task"]==task and row["contrast"] in ("S","J","M","SJ","JS","M-S"):
                k = row["contrast"]
                key = k*2 if len(k)==1 else ("D" if k=="M-S" else k)
                same(d[key],[[float(row[z+s]) for z in ("start","end","delta")]
                             for s in ("","_42","_137","_3072")])
        same(d["D"],d["MM"]-d["SS"])
        same(d["interaction"],d["FM"]-d["FS"])
        for k in "CLF":
            same(d[k+"_avg"],(d[k+"M"]+d[k+"S"])/2)
        for h,b in ("MS","SM"):
            a = d[h+"_A"]
            same(a,sum(d[f"{h}_P{i}"] for i in range(15))/15)
            same(d["C"+h],d[h+"M"]-a)
            same(d["D"],d["C"+h]+d["L"+h]+d["F"+b])
            same(d[h+"_any"],d[h+"_help"]+d[h+"_harm"])
            same(d[h+"_k1"],a)
            same(d[h+"_k15"],d[h+"M"])
            same(d[h+"_span"],d[h+"_far"]-d[h+"_near"])
            for k in ("k1","k3","k5","k9","k15","trim"):
                same(d[h+"_gain_"+k],d[h+"_"+k]-a)
            same(d["C"+h],sum(d[f"{h}_{c}_rescue"]-d[f"{h}_{c}_damage"] for c in range(2))/2)
        for pair in ("MS","SM","JM","MJ"):
            for k in ("","center_","scale_"):
                same(d[k+pair+"_vs_refit"],d[k+pair]-d[pair[-1]*2])


def test_references():
    for task in ("sleep","eyes"):
        d = table("metrics",task)
        levels = table("levels",task)
        assert len(levels)==38
        for k,v in levels.items():
            same(v[:,2],d[k][:,1])
        for prefix in ("orig_","unit_"):
            for name in ("band","cov","model"):
                k = prefix+name
                same(d[k+"_coverage"],d[k+"M"]-d[k+"S"])
            for kind in ("band","cov"):
                for form in ("M","S","_coverage"):
                    same(d[prefix+"vs_"+kind+form],d[prefix+"model"+form]-d[prefix+kind+form])
        for form in "SMJ":
            same(d["orig_model"+form],d[form*2])
    for r in rows("p01y_correlations.csv"):
        n = 14 if r["distance"]=="adjacent" else 15
        assert int(r["valid_boot"])==5000
        same([float(r["pairs_start"]),float(r["pairs_end"])],[60*n]*2)
    for r in rows("p01y_checks.csv"):
        assert r["flips"] in ("0","NA")
