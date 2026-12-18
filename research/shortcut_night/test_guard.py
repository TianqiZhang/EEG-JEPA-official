import unittest
import numpy as np
from physical import targets,layout
from physical_score import predict
from guard_score import residual,spectral
from guard_mechanism import center
from research.p01x import stats
import torch

class Check(unittest.TestCase):
    def test_spectral(self):
        x=np.random.default_rng(2).normal(size=(2,19,30,200))
        f,b=spectral(x)
        self.assertEqual(b.shape,(2,1425))
        np.testing.assert_allclose(f[1],stats(x[1].reshape(19,-1))[1])
        np.testing.assert_allclose(np.exp(b.reshape(2,15,95)).mean(1),np.exp(f))

    def test_folds(self):
        rng=np.random.default_rng(4)
        f=rng.normal(size=(40,10))
        h=rng.normal(size=(40,6))
        person=np.arange(40)//2
        fit=np.arange(20)<15
        v=residual(f,h,person,fit)
        h[:2]+=2
        u=residual(f,h,person,fit)
        h[30:]-=3
        w=residual(f,h,person,fit)
        np.testing.assert_allclose((w-v)[:2],2.)
        np.testing.assert_allclose((w-u)[30:],-3.)

    def test_physical(self):
        a=np.arange(200)/200
        x=np.sin(2*np.pi*10*a)
        self.assertEqual(targets(x)[:5].argmax(),2)
        x[100:]*=2
        self.assertAlmostEqual(targets(x)[-1],np.log(4))

    def test_split(self):
        tr=np.arange(30)<20
        x=np.random.default_rng(3).normal(size=(30,6))
        y=x.copy()
        z=predict([x],y,tr)
        y[~tr]+=100
        np.testing.assert_array_equal(z,predict([x],y,tr))
        np.testing.assert_allclose(z,predict([x,x],y,tr))

    def test_masks(self):
        fit=np.arange(40)<24
        x=np.zeros((80,))
        count=np.zeros(len(x))
        for i,c,t,n in layout(x,fit):
            count[i]+=1
            for v,q,u in zip(c.numpy(),t,n):
                self.assertFalse(set(v)&set(q))
                self.assertTrue(set(u.ravel())<=set(v))
        np.testing.assert_equal(count,4)

    def test_constant(self):
        x=torch.randn(3,19,200,dtype=torch.float64)
        torch.testing.assert_close(center(x+3),center(x))
        y=x.mean(1)
        w=(x-x.mean(0)).mean(1)
        torch.testing.assert_close(y-y.mean(0),w-w.mean(0))

    def test_masked_input(self):
        from guard_encode import p
        from night import hidden
        from panel import masks
        _,_,c,_=masks(2)[0]
        mask=hidden(c)
        x=torch.randn(2,19,30,200)
        net=p.EEGJEPA().context_encoder.eval()
        with torch.no_grad():
            z=net(x,mask)[-1]
            x[mask.bool()]=123.
            torch.testing.assert_close(z,net(x,mask)[-1],rtol=0,atol=0)

    def test_regularization(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(32,9))
        y=rng.normal(size=(32,1))
        fit=np.arange(32)<20
        a=predict([x],y,fit,1.5)
        u=(x-x[fit].mean(0))/x[fit].std(0)/np.sqrt(9*1.5)
        np.testing.assert_allclose(a,u[~fit]@np.linalg.solve(u[fit].T@u[fit]+np.eye(9),u[fit].T@y[fit]))

    def test_padding(self):
        from guard_padding import padded
        conv=torch.nn.Conv2d(2,2,(19,7),padding=(9,3),groups=2)
        x=torch.randn(2,2,1,30).expand(-1,-1,19,-1).contiguous()
        torch.testing.assert_close(conv(x),padded(conv,x,'original'))
        torch.testing.assert_close(padded(conv,x,'channel').std(2),torch.zeros(2,2,30))

    def test_events_and_quality(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import h5py
        from guard_data import extract, NAMES, digest
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            d = 'on003602'
            (root/d).mkdir()
            events = ['EyesClose1','EyesOpen1','EyesClose2','EyesOpen2','EndOfRest']
            (root/d/'rest_events.tsv').write_text('trial_type\tsample\tonset\n'+''.join(
                f'{e}\t{45000*j}\t{45*j}\n' for j,e in enumerate(events)))
            file = root/'fixture.h5'
            with h5py.File(file,'w') as h:
                h.attrs.update(complete=True,sfreq=200,unit='uV',schema='fixture',reference='common')
                g = h.create_group('v')
                g.attrs.update(source_position_json=json.dumps(dict(start_sample_fractional=0)),
                               source_sfreq=1000)
                g.create_dataset('channel_names',data=np.asarray(NAMES,dtype='S'))
                x = np.tile(np.arange(36000)%2,(19,1)).astype('f4')
                x[0,1000] = 300
                x[0,10000] = 100
                g.create_dataset('eeg',data=x)
            st = file.stat()
            plan = dict(dataset_id=d,relative_path='rest_eeg.edf',source_signature=dict(kind='continuous'))
            seg = dict(status='ACCEPT',effective_channels=NAMES,group='v',
                       parent_output_start=0,parent_output_stop=36000,output_start=0)
            admission = json.dumps(dict(binding=dict(plan=plan,size=st.st_size,mtime_ns=st.st_mtime_ns),
                                        segments=[seg])).encode()
            (root/'adm').write_bytes(admission)
            row = dict(**plan,admission='adm',admission_sha256=digest(admission),task='REST',
                       output=file.name,output_bytes=st.st_size,output_schema='fixture',delivery_id=0)
            with patch('sys.argv',['guard_data','strict']):
                strict = extract(row,root,root)
                self.assertEqual([strict[i][1][1] for i in (0,1)],[28000,19000])
            with patch('sys.argv',['guard_data','wide']):
                wide = extract(row,root,root)
                self.assertEqual([wide[i][1][1] for i in (0,1)],[10000,1200])
