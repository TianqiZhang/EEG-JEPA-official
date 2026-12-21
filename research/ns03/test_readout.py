import unittest
import numpy as np
import torch
from . import readout as r,curve


class Heads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_splits(self):
        self.assertEqual(len(set(r.jobs())),72)
        for mode in ('B1','B2'):
            curve.configure(mode)
            self.assertEqual(curve.ARM,mode)
            self.assertEqual(curve.ROOT.name,'curve_b2' if mode=='B2' else 'curve')
        curve.configure('B1')

    def test_replay(self):
        seed=428100
        net=r.ev.encoder().eval()
        torch.manual_seed(seed)
        reference=r.ev.e.Adapt(net.state_dict(),False,r.ev.encoder()).eval()
        for mode in r.MODES:
            model=r.model_for(net,mode,seed).eval()
            for name,p in model.named_parameters():
                if not name.startswith('net.'):
                    self.assertTrue(torch.equal(p,reference.state_dict()[name]))
            self.assertEqual(bool(list(model.net.parameters())),mode=='last1')
            for n in (1,30):
                x=torch.randn(3,15,n,200)
                v=r.cache(net,x,mode,False)
                self.assertFalse(v.requires_grad)
                with torch.no_grad():
                    torch.testing.assert_close(model(v),reference(x),atol=1e-6,rtol=1e-5)

    def test_updates(self):
        net=r.ev.encoder().eval()
        x=torch.randn(40,15,1,200)
        y=np.arange(40)%2
        who=np.arange(40)//2
        dataset=(None,y,who,who>=16,{'16':np.arange(32)[None,:]})
        before={k:v.clone() for k,v in net.state_dict().items()}
        for mode in r.MODES:
            v=r.cache(net,x,mode,False)
            result=r.draw_fit(net,mode,(v,v),dataset,0,42)
            self.assertEqual(result['ba'].shape,(4,))
            self.assertEqual(result['curve'].shape,(28,1 if mode=='fixed' else 3))
            self.assertTrue(all(torch.equal(p,before[k]) for k,p in net.state_dict().items()))
