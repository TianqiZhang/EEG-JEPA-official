"""Check all reported legacy anchors and aggregate tables without refitting."""
import csv
import sys
from pathlib import Path
import numpy as np

CODE = Path(__file__).resolve().parent
ARMS = ('Ahost','G','init')
FIELDS = ('mean','low','high','s42','s137','s3072')


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check(root,task):
    old = read(CODE/'followup'/f'physical_{task}.csv')
    for mode in ('bands','time'):
        prefix = f'{task}_{mode}'
        rows = read(root/(prefix+'.csv'))
        choices = read(root/(prefix+'_cv.csv'))
        assert len(choices)==(27 if mode=='bands' else 81)
        for row in choices:
            grid = [0,.02,.10,float(row['equal']),.50]
            values = [float(row[k]) for k in ('zero','w02','w10','equal_mse','w50')]
            assert values[grid.index(float(row['selected']))] <= min(values)+1e-8
        for rule in ('fixed','cv'):
            table = {r['model']:r for r in rows if r['rule']==rule}
            for name,row in table.items():
                assert int(row['n'])==dict(eyes=13,sleep=16)[task]
                assert all(np.isfinite(float(row[k])) for k in FIELDS)
                if ' minus ' in name:
                    a,b = name.split(' minus ')
                    for k in ('mean',*FIELDS[3:]):
                        assert abs(float(row[k])-float(table[a][k])+float(table[b][k]))<2e-8
            if rule=='fixed':
                for name,anchor in [('B','local')]+[('B+'+a,'plus_'+a) for a in ARMS]:
                    ref, = [r for r in old if r['model']==anchor and
                            r['target']==('bands' if mode=='bands' else 'energy_change')]
                    for k in FIELDS:
                        assert abs(float(ref[k])-float(table[name][k]))<2e-7
        assert len(rows)==2*len(table)
    print(task,'anchors, contrasts and CV verified')


if __name__=='__main__':
    for task in sys.argv[2:]:
        check(Path(sys.argv[1]),task)
