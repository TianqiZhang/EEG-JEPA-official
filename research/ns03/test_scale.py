import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import b2_pack as pack, scale, curve


class Scale(unittest.TestCase):
    def test_nesting(self):
        rng=np.random.default_rng(11)
        full=rng.normal(size=(11,15,8,200)).astype('f4')
        big=np.arange(11)*5
        small=big[[0,4,7,8,10]]
        mask=pack.nesting(small,big)
        for a,b in [(0,2),(2,4),(4,11),(7,9)]:
            x=full[a:b]
            m=mask[a:b]
            np.testing.assert_array_equal(pack.merge_chunk(m,x[m],x[~m]),x)
        with self.assertRaises(AssertionError):
            pack.nesting(np.array([1,4]),big)

    def test_resume_stream(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            src=root/'extension.npy'
            np.save(src,np.zeros((3,15,8,200),'f4'))
            (root/'extension.log').write_text('B2 0 1\n')
            (root/'seal').touch()
            from types import SimpleNamespace
            for offset in [0,47,96001]:
                buf=io.BytesIO()
                with patch.multiple(pack,WORK=root,META=root/'seal',PART=src,BASE=1,TOTAL=4), \
                     patch.object(pack.sys,'stdout',SimpleNamespace(buffer=buf)):
                    pack.stream(offset)
                self.assertEqual(src.read_bytes()[offset:],buf.getvalue())

    def test_manifest(self):
        self.assertEqual(curve.STEPS,[4000,20000,50000])
        self.assertEqual(scale.SEEDS,[42,137,3072])
        self.assertEqual(set(curve.ORDER),set(scale.ORDER))
        self.assertEqual(len(scale.ORDER)*len(scale.SEEDS),18)
        self.assertFalse(scale.Q['open_r07'])

    def test_shared_gpu_pool(self):
        from unittest.mock import Mock
        from contextlib import ExitStack
        with tempfile.TemporaryDirectory() as d, ExitStack() as ctx:
            tmp=Path(d)
            (tmp/'data').mkdir()
            (tmp/'data'/'B2.json').touch()
            start=Mock(return_value=Mock(poll=Mock(return_value=0)))
            ctx.enter_context(patch.multiple(scale,WORK=tmp,RUNS=tmp,
                load_data=lambda a:(np.zeros(1),None),idle=lambda g:g==2,
                ready=lambda s:True,initial=Mock(),launch=start))
            ctx.enter_context(patch.object(scale.ev,'weights'))
            ctx.enter_context(patch.object(scale.time,'sleep'))
            for seed in scale.SEEDS:
                (tmp/f'B2.{seed}').mkdir()
            def launch(g,cmd,name):
                (tmp/name/'complete.json').touch()
                return Mock(poll=Mock(return_value=0))
            start.side_effect=launch
            scale.train([2,0,1,3])
            self.assertEqual([(c.args[0],c.args[2]) for c in start.call_args_list],
                             [(2,'B2.42'),(2,'B2.137'),(2,'B2.3072')])
