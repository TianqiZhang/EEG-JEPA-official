"""Synthetic CPU contracts. No research checkpoint or EEG is needed."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from . import pools, train, evaluate, events, stage
from .common import OLD, NEW, Q
from .tu_check import valid


class Preparation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_hold(self):
        for d in Q['reserve']+['ds007827','nm000246','on004602','junk']:
            self.assertFalse(pools.allowed(d))
        self.assertTrue(pools.allowed('on003602'))
        self.assertFalse(pools.independent('ds006861'))

    def test_allocation(self):
        groups = list(pools.paired_groups(dict(a=[1],b=range(12),c=range(12)),
                                          dict(x=range(7),y=range(5),z=[3]),11))
        self.assertEqual([p[2] for p in groups],[1,5,5])
        self.assertEqual(len(set(p[1] for p in groups)),3)
        self.assertTrue(all(q<=big for _,_,q,big in groups))
        np.testing.assert_equal(pools.quota([1,3,11],7),[1,3,3])
        with self.assertRaises(ValueError):
            list(pools.paired_groups(dict(a=range(10)),dict(b=[]),2))

    def test_scale(self):
        x=np.random.default_rng(5).normal(0,8,(3,15,8,200)).astype('f4')
        a,b=np.zeros((3,16,8,200),'f4'),np.zeros((3,19,8,200),'f4')
        a[:,NEW],b[:,OLD]=x/100,x
        u,v=pools.project(a,True),pools.project(b,False)
        np.testing.assert_allclose(u,v,atol=1e-7)
        np.testing.assert_allclose(u.mean(1),0,atol=1e-7)
        self.assertTrue(valid(u).all())
        u[0,0]=0
        u[1,1,0,0]=np.nan
        u[2,0,0,0]=10
        self.assertFalse(valid(u).any())

    def test_offsets(self):
        a = np.random.default_rng(1).normal(size=(5,19,30,200)).astype('f4')
        ids = np.array([14,3,0,2,8])
        direct = np.stack([a[i//3,:,i%3*8:i%3*8+8] for i in ids])
        y = stage.select(a,ids,False)
        np.testing.assert_array_equal(y,pools.project(direct,False))
        z = a[:,OLD,:24].reshape(len(a),15,3,1600).transpose(0,2,1,3)
        qc = pools.car(z.reshape(-1,15,1600))/100
        np.testing.assert_array_equal(y.reshape(-1,15,1600),qc[ids])

    def test_packing(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d, patch.dict(stage.COUNTS,{True:130,False:130}):
            root = Path(d)
            for atlas in [True,False]:
                arm = 'B1' if atlas else 'B0'
                shape = (130,16,8,200) if atlas else (130,19,30,200)
                x = np.random.default_rng(13).normal(size=shape).astype('f4')
                src,dst = root/'source.npy',root/'output.npy'
                if atlas:
                    x *= .1
                    np.save(src,x)
                else:
                    x.tofile(src)
                ix = np.array([0,127,128,129] if atlas else [0,1,383,387,389])
                out = stage.materialize(arm,ix,src,dst,stage.digest(src))
                self.assertEqual(out,stage.digest(dst))
                np.testing.assert_equal(np.load(dst),stage.select(x,ix,atlas))

    def test_equal_weight(self):
        values = [np.ones((3,20,n))*k for k,n in [(1,4),(5,10)]]
        out = evaluate.family_stats(values)
        for k in ['mean','low','high','s42','s137','s3072']:
            self.assertEqual(out[k],3)
        self.assertEqual(out['positive'],20)

    def test_fake_summary(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            root=Path(d)
            (root/'dev.json').write_text(json.dumps({t:'hash' for t in evaluate.TASKS}))
            for t in evaluate.TASKS:
                for i,cell in enumerate(['init','B0','B1','B2']):
                    for seed in Q['seeds']:
                        for mode in ['full','frozen']:
                            y=np.full((20,4),float(i))
                            np.savez(root/f'{cell}.{seed}.{t}.{mode}.npz',token='ok',
                                     Z=y,Z_pre=y/2,simple=0*y,simple_pre=0*y)
            with patch.multiple(evaluate,OUT=root,WORK=root,TABLES=root,
                                dataset=lambda t:(None,'hash'),weights=lambda *a:(None,'key'),
                                stamp_key=lambda *a:'ok'):
                evaluate.aggregate(['B0','B1','B2'])
                self.assertIn('event,frozen,B1-B0_post_minus_pre,0.5', (root/'core.csv').read_text())
                self.assertIn('state,full,B2-B1,1.0',(root/'core.csv').read_text())

    def test_labels(self):
        self.assertEqual([events.code('auditory',i) for i in ['70','80','180']],[1,0,None])
        self.assertEqual([events.code('visual',i) for i in ['33','32','06']],[1,0,None])

    def test_replay(self):
        a=np.stack(list(train.indices(13,42,0,9,5)))
        b=np.stack(list(train.indices(13,42,4,9,5)))
        np.testing.assert_equal(a[4:],b)
        for v in a.flatten()[:39].reshape(3,13):
            np.testing.assert_equal(np.sort(v),np.arange(13))
        masks=train.Masks(42,4,0,20)
        for i in range(15):
            _,c,t=masks[i]
            _,cr,tr=train.Masks(42,4,i,20)[0]
            self.assertTrue(torch.equal(c,cr) and torch.equal(t,tr))
            ix=torch.cat((c,t),1).sort(1).values
            self.assertTrue(torch.equal(ix,torch.arange(120).expand(4,-1)))

    def test_trace_pair(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from json import dumps
        with TemporaryDirectory() as d:
            path = Path(d)/'log'
            def pair(loss):
                path.write_text(dumps(dict(step=1,batch='a1'*32,loss=loss))+'\n')
                return train.trace_hashes(path,1)
            a,b=pair(1),pair(2)
            self.assertNotEqual(a[0],b[0])
            self.assertEqual(a[1],b[1])
            with self.assertRaises(ValueError):
                train.trace_hashes(path,2)

    def test_gradient(self):
        m,opt=train.build(42,'cpu')
        _,c,t=train.Masks(42,2,0,2)[0]
        with patch.object(opt,'step'),patch.object(m,'update_target_encoder'):
            row=train.update(m,opt,torch.randn(2,15,8,200),c,t,
                             train.schedule(1,100000),'A',0,88)
        self.assertTrue(np.isfinite(row['loss']) and row['grad']>0)

    def test_lengths(self):
        enc=evaluate.encoder()
        model=evaluate.e.Adapt(enc.state_dict(),False,enc).eval()
        with torch.no_grad():
            for n in (1,8,30):
                x=torch.randn(2,15,n,200)
                self.assertEqual(enc(x)[-1].shape,(2,15*n,200))
                self.assertEqual(model(x).shape,(2,2))
        self.assertEqual(evaluate.e.bands(np.ones((2,15,6000))).shape,(2,75))


if __name__=='__main__':
    unittest.main()
