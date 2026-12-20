"""Candidate source-family flags. Only aggregate counts leave the private workspace."""
import csv
import json
import os
from pathlib import Path
import re
import sqlite3
from collections import defaultdict
from research.ns02.pack import DB
from research.shortcut_night.summarize import save
from .common import TABLES, digest
from .pools import META, allowed

DEV = ['on004148','on007181','on007172','on006866','on007069','on007056']


def norm(t):
    return re.sub('[^a-z0-9]','',str(t).lower())


def main():
    fit = Path(os.environ['ATLAS'])/'fit.tsv'
    assert digest(fit)==META and digest(Path('db'))==DB
    with fit.open() as f:
        candidates = {r[0] for r in csv.reader(f,delimiter='\t') if allowed(r[0])}
    base = Path(os.environ['BIDS'])
    docs = {d:json.loads((base/d/'dataset_description.json').read_text()) for d in candidates.union(DEV)}
    db = sqlite3.connect(Path('db').resolve().as_uri()+'?mode=ro',uri=True)
    people,tasks = defaultdict(set),defaultdict(set)
    for d in docs:
        for t,s in db.execute('select distinct task,subject from recordings where dataset_id=?',(d,)):
            people[d].add(s)
            if t: tasks[d].add(norm(t))
    rows = []
    for a in DEV:
        for b in sorted(candidates):
            def authors(d):
                return {norm(x) for x in docs[d].get('Authors') or [] if norm(x)}
            def same(field):
                v = norm(docs[a].get(field,''))
                return bool(v and v==norm(docs[b].get(field,'')))
            common = len(authors(a)&authors(b))
            matching = tasks[a]&tasks[b]
            if common>=2 or same('DatasetDOI') or same('Name') or matching:
                rows.append(dict(dev=a,source=b,authors=common,doi=same('DatasetDOI'),
                           name=same('Name'),common_tasks=len(matching),
                           common_ids=len(people[a]&people[b])))
    save(TABLES,'relations',rows)
    print('candidate metadata',len(candidates),'flagged',len(rows))


if __name__=='__main__':
    os.umask(0o077)
    main()
