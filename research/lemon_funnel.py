"""Render counts only from the X1 admission ledger."""
import csv
import json
from pathlib import Path
import sys

from research.p01x import sha, check


def funnel(logs,fit):
    group = [l for l in logs if l["fit"]==fit]
    valid = [l for l in group if l["stage"]=="pass"]
    selected = [l for l in valid if l["selected"]]
    good = [{int(i)%2 for i,b in l["blocks"].items() if b["status"]=="pass"} for l in valid]
    row = dict(fold="fit" if fit else "test",people=len(group),
               events=sum(l["stage"]!="missing" for l in group),
               complete=sum(l["stage"] in ("clock","pass") for l in group),
               clock=len(valid),any_window=sum(map(bool,good)),
               both=sum(len(s)==2 for s in good),paired=len(selected))
    for name,k in [("open",0),("closed",1)]:
        blocks = [b for l in valid for i,b in l["blocks"].items() if int(i)%2==k]
        for status in ("coverage","peak","flat","nonfinite","duplicate","pass"):
            row[name+"_"+status] = sum(b["status"]==status for b in blocks)
        for period,late in [("early",False),("late",True)]:
            row[period+"_"+name] = sum((l["selected"]>8)==late and
                                        l["selected"]%2==k for l in selected)
    return row


if __name__=="__main__":
    path = Path(sys.argv[1])
    buf = path.read_bytes()
    check(sha(buf)==path.stem,"ledger")
    logs = json.loads(buf)["logs"]
    rows = [funnel(logs,fit) for fit in (True,False)]
    writer = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
