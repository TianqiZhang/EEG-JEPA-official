import unittest
import numpy as np
from research.ns02.native import extract, SPANS
from research.ns02.native_eval import eligible, plans
from research.ns02.extra import clean


class TestNative(unittest.TestCase):
    def test_limits_and_qc(self):
        rng = np.random.default_rng(42)
        signal = rng.normal(size=(19,6000)).astype('f4')
        for width, index in SPANS.items():
            x = signal[:, :width*200].copy()
            start = index*200
            self.assertIsNone(extract(x,start-1,width))
            self.assertIsNone(extract(x,start+1,width))
            wave = extract(x,start,width)
            np.testing.assert_array_equal(wave[:,start:start+200], clean(x[:,start:start+200]))
            x[-1,-1] = 250
            self.assertIsNone(extract(x,start,width))

    def test_paired(self):
        who = np.repeat(np.arange(54),4)
        y = np.tile([0,0,1,1],54)
        y[-4:] = 1
        keep = np.isin(who,eligible(y,who))
        self.assertEqual(keep.sum(),53*4)
        test = who >= 33
        ix = plans(y[keep],who[keep],test[keep])
        self.assertEqual(ix.shape,(20,32))
        self.assertFalse(test[ix].any())
        for j in ix:
            self.assertEqual(len(set(who[j])),16)
            np.testing.assert_array_equal(who[j[::2]],who[j[1::2]])
            np.testing.assert_array_equal(y[j],np.tile([0,1],16))
