import unittest
import numpy as np
import torch
from boundary import mask_ramp
from summarize import aggregate, interval, resample

class Analysis(unittest.TestCase):
    def test_person_weight(self):
        x = np.array([[0.,0.,2.],[np.nan,0.,4.]])
        z = aggregate({'loss':np.repeat(x[...,None],4,axis=2)},[1,1,2])
        a,w,m = z['loss']
        self.assertEqual((w,m),(3,5))
        self.assertEqual(a[-1].mean(),1.5)
        self.assertEqual(interval(a[-1:], [42])['n'],2)

    def test_paired_bootstrap(self):
        a = np.arange(21.).reshape(3,7)
        ix = np.random.default_rng(9000).integers(7,size=(2000,7))
        expected = a.mean(0)[ix].mean(1)
        np.testing.assert_allclose(expected,resample(7)@a.mean(0))
        row = interval(a,[42,137,3072])
        np.testing.assert_allclose(np.quantile(expected,[.025,.975]),[row['low'],row['high']])
        self.assertEqual(row['n'],7)

    def test_ratio(self):
        a = np.array([[2.,2.,4.]])
        b = np.array([[1.,1.,2.]])
        self.assertEqual(interval(a,[42],b)['mean'],2.)
        self.assertTrue(np.isnan(interval(a,[42],b*0)['mean']))

    def test_boundary(self):
        m = torch.tensor([False,True,True,True,False])[None,None,:,None]
        w,edge = mask_ramp(m,20)
        self.assertEqual(edge.tolist(),[[[False,True,False,True,False]]])
        self.assertEqual(float(w[0,0,1,0]+w[0,0,3,-1]),0.)
        self.assertEqual(float(w[0,0,2].min()),1.)
        self.assertEqual(float(w[0,0,0].max()),0.)
        self.assertEqual(float(w[0,0,1,20]),1.)

if __name__=='__main__':
    unittest.main()
