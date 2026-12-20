import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from . import paired


class PairCheck(unittest.TestCase):
    def test_gate(self):
        with TemporaryDirectory() as tmp, patch.object(paired,'RUNS',Path(tmp)):
            self.assertFalse(paired.verify(42,2))
            for arm in ['B0','B1']:
                root = Path(tmp)/(arm+'.42')
                root.mkdir()
                (root/'config.json').write_text(json.dumps(dict(arm=arm,seed=42,queue=paired.Q,
                                                code=paired.revision(),init='same')))
                trace = root/'trace.jsonl'
                trace.write_text(json.dumps(dict(step=1,loss=1,grad=1,batch='a'))+'\n')
            self.assertFalse(paired.verify(42,2))
            self.assertTrue(paired.verify(42,1))
            trace.write_text(json.dumps(dict(step=1,loss=1,grad=1,batch='b'))+'\n')
            with self.assertRaises(AssertionError):
                paired.verify(42,1)

    def test_idle(self):
        with patch.object(paired.subprocess,'check_output',side_effect=['1, 0','100, 0','1, 35']):
            self.assertTrue(paired.idle(0))
            self.assertFalse(paired.idle(1))
            self.assertFalse(paired.idle(2))
