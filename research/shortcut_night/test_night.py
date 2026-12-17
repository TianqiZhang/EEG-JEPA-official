"""CPU synthetic tests. Run with the private run directory as cwd."""
import unittest
import numpy as np
import torch
from night import (EEGJEPA, Treatment, residual, binary, hidden, pick, student,
                   erank, compute_min_distances)
from panel import masks, donors, nearest
from cache import choices, sparse, priority, graph
from diagnose import phase, templates, transforms, stats, loss
from geometry import delete_sets
from probes import rank, location
from models.eeg_jepa import compute_structured_latent_loss

class Design(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_full_grid_partition(self):
        for _,_,c,t in masks(3):
            self.assertTrue(torch.equal(hidden(c),binary(t,len(c),19,30)))
            self.assertTrue(torch.equal(torch.cat([c,t],1).sort().values,torch.arange(570).expand(len(c),570)))

    def test_pulse(self):
        t = torch.tensor([[10*30+21]])
        x = torch.zeros(1,19,30,200)
        x[0,10,21,13] = 3.
        self.assertEqual(float(pick(x.flatten(1,2),t)[0,0,13]),3.)
        self.assertEqual(int(binary(t,1,19,30)[0,10,21]),1)

    def test_templates(self):
        a = torch.randn(4,19,1,9)+torch.randn(4,1,30,9)
        g = templates(a.flatten(1,2))
        torch.testing.assert_close(g['joint'],g['add'])
        v = a.flatten(1,2)[:,None].expand(-1,3,-1,-1)
        self.assertEqual(float(loss(v,v.roll(1,1)).max()),0.)
        self.assertTrue(stats(v,v,v,v)['center'].isnan().all())

    def test_signal(self):
        v = torch.eye(8)[None,:,None].expand(4,-1,570,-1)
        self.assertGreater(loss(v,v.roll(1,1)).mean(),0.)
        self.assertEqual(float(loss(v,v).max()),0.)

    def test_constant(self):
        self.assertEqual(erank(torch.ones(10,8)),0.)
        self.assertEqual(float(rank(torch.ones(10,8))),0.)
        self.assertAlmostEqual(float(rank(torch.eye(10))),9.,places=5)

    def test_location(self):
        a = torch.eye(19).repeat_interleave(30,0)[None,None].repeat(1,6,1,1)
        v = location(a,a)
        self.assertAlmostEqual(float(v['channel']),1.)
        self.assertAlmostEqual(float(v['time']),1/30)
        self.assertLess(float(v['shuffle_c']),.5)

    def test_residual(self):
        x = torch.randn(3,570,12,requires_grad=True)
        for scale in (True,False):
            z = residual(x,scale).unflatten(1,(19,30))
            self.assertFalse(z.requires_grad)
            for d in ((0,2),(0,1)):
                self.assertLess(float(z.mean(d).abs().max()),1e-5)
            if scale:
                torch.testing.assert_close(z.square().mean(),x.square().mean())

    def test_no_leakage(self):
        net = EEGJEPA().eval()
        x = torch.randn(2,19,30,200)
        c = torch.arange(0,570,2).expand(2,-1)
        t = c+1
        with torch.no_grad():
            a = net(x,c,t,hidden(c))
            for arm in ('A','R','RMS'):
                b = Treatment(net,arm)(x,c,t,hidden(c),True)[0]
                for j in range(4 if arm=='A' else 3):
                    for u,v in zip(a[j],b[j]):
                        torch.testing.assert_close(u,v,atol=1e-5,rtol=1e-4)
            c = c[:,12:]
            y = torch.where(hidden(c).bool()[...,None],x*13,x)
            for u,v in zip(student(net,x,c,t)[1],student(net,y,c,t)[1]):
                torch.testing.assert_close(u,v,rtol=0,atol=0)

    def test_invalid_token(self):
        c,t = torch.tensor([[0]]),torch.tensor([[1,2]])
        a,b = torch.zeros(1,1,3),torch.zeros(1,2,3)
        pred = b.clone()
        pred[:,1] = 22.
        _,p,_ = compute_structured_latent_loss([a],[pred],[a],[b],c,t,30,0,
                                               tgt_valid_mask=torch.tensor([[True,False]]))
        self.assertEqual(p,0.)
        self.assertEqual(int(compute_min_distances(c,t,30)),1)

    def test_phase(self):
        x = torch.randn(3,19,6000)
        f = torch.fft.rfft(x)
        for share in [False,True]:
            g = torch.fft.rfft(phase(x,share,torch.Generator().manual_seed(19)))
            torch.testing.assert_close(f.abs(),g.abs(),atol=1e-4,rtol=1e-4)
            if share:
                torch.testing.assert_close(f*f[:,0:1].conj(),g*g[:,0:1].conj(),atol=.05,rtol=1e-4)
            torch.testing.assert_close(f[...,[0,-1]],g[...,[0,-1]],atol=1e-4,rtol=1e-4)

    def test_visible(self):
        x = torch.randn(2,19,30,200)
        m = torch.rand(2,19,30,1)>.5
        fn = lambda a:dict(transforms(a,m,torch.Generator().manual_seed(17)))['visible']
        torch.testing.assert_close(fn(x),fn(x+m*2),atol=0,rtol=0)

    def test_donor_exclusion(self):
        a,b = donors(np.array([0]),np.array([0,0,0,1,2]),np.array([0,500,12000,0,0]),
                     np.array([11,12,13,11,14]),np.arange(5),np.random.default_rng(17))
        self.assertTrue((a==4).all() and (b==2).all())

    def test_visible_nn(self):
        x = torch.randn(7,19,30,200)
        pack = dict(ids=np.array([0]),allowed=np.arange(7),who=np.arange(7),dig=np.arange(7),
                    other=np.array([[1,2,3]]),score=[(0,0,torch.arange(285)[None],None)])
        a = nearest(pack,x)[0]
        x.flatten(1,2)[:,285:] = 50.
        b = nearest(pack,x)[0]
        for v,w in zip(a,b):
            np.testing.assert_array_equal(v,w)

    def test_spatial(self):
        t,s = graph()
        self.assertEqual(np.isfinite(t[:,0]).sum(),1)
        self.assertEqual(np.isfinite(t[:,1]).sum(),2)
        self.assertTrue((np.isfinite(s).sum(0)==2).all())
        u,v = np.where(np.isfinite(s))
        self.assertTrue((u%30==v%30).all() and (u//30!=v//30).all())

    def test_removal(self):
        c = np.arange(0,570,2)[None].repeat(3,0)
        adj = sparse(graph().min(0))
        g,q,n = choices(c,adj,np.random.default_rng(17))
        self.assertEqual(g.shape,q.shape)
        sets,n,k,_ = delete_sets(c,adj,np.random.default_rng(17))
        self.assertTrue(np.isfinite(priority(c,adj)[sets[0]]).all())
        for mask in sets[:4]:
            self.assertTrue((mask.sum(1)==k).all())
        self.assertFalse((sets[-1]&sets[0]).any())

    def test_ema(self):
        net = EEGJEPA()
        x = next(p for p in net.context_encoder.parameters() if p.requires_grad)
        i = next(i for i,p in enumerate(net.context_encoder.parameters()) if p is x)
        y = list(net.target_encoder.parameters())[i]
        saved = y.clone()
        with torch.no_grad():
            x.add_(.25)
        net.update_target_encoder(.75)
        torch.testing.assert_close(y,.75*saved+.25*x.detach())

if __name__=='__main__':
    unittest.main()
