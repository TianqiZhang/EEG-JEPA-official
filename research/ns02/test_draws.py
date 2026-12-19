import unittest
import numpy as np
from research.ns02.draws import jobs, variation


class DrawTest(unittest.TestCase):
    def test_design(self):
        work = list(jobs())
        self.assertEqual(len(work), len(set(work)))
        self.assertEqual(len(work), 540)
        self.assertEqual(sum(j[-1] >= 5 for j in work), 405)
        self.assertEqual({j[2:4] for j in work}, {('full', '16')})

    def test_crossed(self):
        a = np.array([1., 0., -1.])[:, None]
        b = np.array([-3., 3.])
        v = variation(7 + a + b)
        self.assertAlmostEqual(v['seed_sd'], a.std())
        self.assertAlmostEqual(v['draw_sd'], 3.)
        self.assertAlmostEqual(v['residual_rms'], 0.)
        w = variation(a * b)
        self.assertEqual(w['positive'], 0)
        self.assertAlmostEqual(w['residual_rms'], np.sqrt(6))

    def test_capacity(self):
        from research.ns02.capacity import source, counts, CHANNELS
        self.assertIsNone(source('foo/unknown'))
        self.assertIsNone(source('on123456/nm123456'))
        self.assertEqual(source('files/ds123456/a'), 'on123456')
        names = dict(enumerate(CHANNELS, 1))
        row = dict(ids=list(names), count=18)
        self.assertEqual(counts(row, names)['literal'], 1)
        names[CHANNELS.index('T3')+1] = 'T7'
        self.assertEqual(counts(row, names)['literal'], 0)
        self.assertEqual(counts(row, names)['with_alias'], 1)
        row['count'] -= 1
        self.assertEqual(counts(row, names)['with_alias'], 0)
