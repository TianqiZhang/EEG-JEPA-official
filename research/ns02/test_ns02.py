import unittest,json,hashlib
from pathlib import Path
import numpy as np
import torch
from research.ns02 import evaluate as e,extra,runner
from research.p01x import stats
from research.train import schedule,StepMasks
from research.ns02.pack import sha

class TestNS02(unittest.TestCase):
    def test_queue(self):
        a=json.loads(Path(__file__).with_name('actual.json').read_text())
        tags=sum(a['lanes'],[])
        self.assertEqual(sorted(tags),sorted(c['id']+'.'+str(s) for c in a['cells'] for s in a['seeds']))
        self.assertEqual(sum(c['steps'] for c in a['cells'])*3,504000)
        self.assertFalse(a['open_r07'])
        for c in a['cells']:
            self.assertEqual(c['hours']*120,c['windows'])
            self.assertAlmostEqual(schedule(c['steps'],c['steps'])['ema'],1.)
            self.assertAlmostEqual(schedule(c['steps']//10,c['steps'])['lr'],2e-4)

    def test_heads(self):
        torch.set_num_threads(1)
        state=e.EEGJEPA().context_encoder.state_dict()
        for partial in (False,True):
            torch.manual_seed(7)
            m=e.Adapt(state,partial)
            self.assertEqual(m(torch.randn(2,19,1,200)).shape,(2,2))
            self.assertEqual(m(torch.randn(1,19,30,200)).shape,(1,2))
            self.assertEqual(m.net.layers[0].linear1.weight.requires_grad,not partial)
            self.assertTrue(m.net.layers[-2].linear1.weight.requires_grad)
            self.assertTrue(m.net.layers[-1].linear1.weight.requires_grad)
            self.assertFalse(m.net.patch_embedding.mask_encoding.requires_grad)

    def test_bands(self):
        x=np.random.default_rng(9).normal(size=(2,19,6000))
        np.testing.assert_allclose(e.bands(x)[1],stats(x[1])[1])

    def test_split(self):
        who=np.arange(60).repeat(8)
        y=np.tile([0,1],len(who)//2)
        test=who>=40
        plans=extra.designs(who,y,test)
        for k,plan in plans.items():
            for ix in plan:
                self.assertFalse(test[ix].any())
                self.assertEqual(len(ix),len(set(ix)))
                a,b=e.split(ix,y,who)
                self.assertFalse(set(who[a])&set(who[b]))
                self.assertEqual(set(ix),set(a)|set(b))
        self.assertNotIn('256',plans)
        self.assertIsNone(e.split(np.arange(4),y,who))

    def test_csp_and_ba(self):
        x=np.random.default_rng(4).normal(size=(20,19,400))
        y=np.arange(20)%2
        ix=np.arange(10)
        r=e.csp(x,y,ix)
        x[10:]*=10
        np.testing.assert_allclose(e.csp(x,y,ix)[:10],r[:10])
        np.testing.assert_allclose(e.ba(np.zeros(20),y,np.arange(20)//2),50.)

    def test_mask(self):
        a=StepMasks(42,3,1,2)[0]
        b=StepMasks(42,3,0,2)[1]
        runner.equal(a,b)
        self.assertEqual(a[1].shape[-1]+a[2].shape[-1],570)

    def test_extra(self):
        x=np.ones((19,600))
        self.assertFalse(extra.ok(x,600))
        w=np.random.default_rng(2).normal(size=(19,600))
        self.assertIsNone(extra.pair(w,100,200))
        np.testing.assert_allclose(extra.pair(w,200,200)[0],w[:,:200])
        self.assertEqual(sha(w),hashlib.sha256(w.tobytes()).hexdigest())

    def test_statistics(self):
        from research.ns02.results import stats,contrasts
        y=np.array([0,1,1,1])
        self.assertEqual(stats(np.tile(y*100,(3,1)),y)['mean'],50.)
        v=np.full((3,2,4),3.)
        np.testing.assert_array_equal(contrasts(dict(A0=v,A5=v*2))['A5 minus A0'],v)

    def test_unequal_all(self):
        import tempfile
        from unittest.mock import patch
        who=np.arange(55)
        test=who>=36
        y=(who%3==0).astype(int)
        plans=extra.designs(who,y,test)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            np.savez(root/'covid.npz',x=np.zeros((55,1,19,20)),who=who,test=test,y=y,**plans)
            with patch.object(e,'Path',return_value=root):
                v=e.read('covid')[-1]['all']
                self.assertEqual(len(v[0]),36)

    def test_acquisition_boundary(self):
        pos=dict(start_seconds=5.2,start_sample_fractional=5200,stop_sample_fractional=51200,achieved_output_sfreq=200)
        self.assertEqual(extra.acquisition_start(pos,9200),1040)
        with self.assertRaises(AssertionError):
            extra.acquisition_start(pos,8200)
