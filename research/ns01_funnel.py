"""Aggregate private admission ledgers only."""
from collections import Counter
from pathlib import Path
import json,csv,sys
root=Path(sys.argv[1])
rows=[]
for task,n,cut in [('auditory','ns01data',63),('words','ns01words',66)]:
 logs=json.loads((root/n/'ledger.json').read_bytes())
 for fold in (True,False):
  a=[v for v in logs if (v['group']<cut)==fold and 'reason' not in v]
  good=[v for v in a if 'selected' in v]
  assert len({l['group'] for l in good})==len(good)
  print(task,fold,Counter(v.get('hand') for v in good))
  for k in (0,1):
   q=[u for v in a for u in v['candidates'] if u['label']==k]
   rows.append(dict(task=task,fold='fit' if fold else 'test',label=k,records=len(a),people=len({l['group'] for l in a}),selected=len(good),windows=len(q),raw_peak=sum(u.get('raw_peak',u['qc']=='peak') for u in q),peak=sum(u['qc']=='peak' for u in q),passed=sum(u['qc']=='ok' for u in q)))
with open(sys.argv[2],"w") as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
 w.writeheader();w.writerows(rows)
