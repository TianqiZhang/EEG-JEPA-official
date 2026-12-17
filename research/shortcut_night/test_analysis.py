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

    def test_disjoint(self):
        from disjoint import split_indices
        who = np.repeat(np.arange(60)[:,None],570,1)
        a,b = split_indices(who)
        self.assertFalse(set(a.ravel())&set(b.ravel()))
        self.assertEqual(a.shape,(30,570))

    def test_matched(self):
        from matched import sets
        c = np.array([np.delete(np.arange(570),np.arange(i,570,6)) for i in range(3)])
        v,k = sets(c,'union',5)
        self.assertTrue((v[0].sum(1)<=k).all())
        self.assertFalse((v[0]&v[1:4]).any())
        for j in range(19):
            counts = (v & (c//30==j)).sum(-1)
            self.assertTrue((counts==counts[0]).all())

    def test_boundary(self):
        m = torch.tensor([False,True,True,True,False])[None,None,:,None]
        w,edge = mask_ramp(m,20)
        self.assertEqual(edge.tolist(),[[[False,True,False,True,False]]])
        self.assertEqual(float(w[0,0,1,0]+w[0,0,3,-1]),0.)
        self.assertEqual(float(w[0,0,2].min()),1.)
        self.assertEqual(float(w[0,0,0].max()),0.)
        self.assertEqual(float(w[0,0,1,20]),1.)


class Coverage(unittest.TestCase):
    def test_coordinates(self):
        from aligned import coordinates
        add = torch.ones(1,1,3,4)
        residual = torch.arange(12.).reshape_as(add)
        for arm in ('A','G','Q','R','RQ','RG','RMS','Fixed'):
            p = residual + add if arm in ('A','G','Q') else residual
            if arm in ('RMS','Fixed'):
                p = p*2
            a,b = coordinates(arm,p,residual+add,add,.5)
            self.assertTrue(torch.equal(a,b))

    def test_source_weights(self):
        from sources import equal
        z = equal([np.zeros((3,2)),np.full((3,20),4.)])
        self.assertEqual([z[k] for k in ('mean','low','high')],[2.,2.,2.])

    def test_inventory(self):
        from coverage_table import design
        units = list(design())
        self.assertEqual(len(set(units)),len(units))
        for mode,count in dict(main=95,probe=95,geo1=95,spectral=95,geo2=6,matched=3,
                               boundary=3,disjoint=36,triple=24).items():
            self.assertEqual(sum(m==mode for *_,m in units),count)
        self.assertEqual(sum(m.startswith('transfer-') for *_,m in units),570)

if __name__=='__main__':
    unittest.main()
