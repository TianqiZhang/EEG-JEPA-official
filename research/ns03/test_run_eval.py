import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from . import run_eval as r


class Queue(unittest.TestCase):
    def test_lanes(self):
        cells=r.jobs()
        self.assertEqual(len(set(cells)),54)
        self.assertEqual({c for c,s,t in cells},{'init','B0','B1'})
        for count in (4,6):
            split=[cells[i::count] for i in range(count)]
            self.assertCountEqual(sum(split,[]),cells)
        self.assertEqual(sum(20*(1 if t in r.e.STATES else 2) for c,s,t in cells),1800)

    def test_validation(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(r,'OUT',Path(temp)):
            path=Path(temp)/'B0.42.words.full.npz'
            row=np.ones((20,26))
            np.savez(path,Z=row,token='t')
            with self.assertRaises(AssertionError):
                r.check(r.jobs()[0],'full')
            np.savez(path,Z=row,Z_pre=row,token='t')
            r.check(r.jobs()[0],'full')
            row[0,0]=np.nan
            np.savez(path,Z=row,Z_pre=row,token='t')
            with self.assertRaises(AssertionError):
                r.check(r.jobs()[0],'full')
