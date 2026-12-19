import json
import unittest
from unittest.mock import patch
import torch
from research.ns02 import catalog, context, long500, core
from research.pilot import CHANNELS


class TestExtension(unittest.TestCase):
    def test_schedule(self):
        with patch.object(core, 'QUEUE', core.QUEUE), patch.object(core, 'mask_stream'):
            long500.register()
            self.assertEqual(core.QUEUE['cells'][-1]['hours'], 500)
            self.assertEqual(core.QUEUE['cells'][-1]['steps'], 100000)
            self.assertEqual(core.QUEUE['cells'][-1]['id'], 'A6')

    def test_center(self):
        wave = torch.arange(2*19*30*200).reshape(2,19,30,200).float()
        got = context.readout(lambda x: [x.flatten(1,2)], wave, 14)
        torch.testing.assert_close(got, wave[:,:,14].flatten(1)/100)

    def test_catalog(self):
        self.assertTrue({'on007827','on004602','nm000289'} <= catalog.HOLD)
        ch = ['EEG '+c+'-REF' for c in CHANNELS]
        seg = dict(status='ACCEPT', effective_channels=ch, output_start=0, output_stop=30000,
                   source_position=dict(achieved_output_sfreq=200))
        plan = dict(dataset_id='test', relative_path='a', source_signature=dict(kind='continuous'))
        row = dict(plan, output_bytes=10, admission_sha256=None)
        data = dict(binding=dict(plan=plan, size=10), segments=[
            seg, dict(seg, status='REJECT'), dict(seg, effective_channels=ch[:-1]),
            dict(seg, output_stop=4500), dict(seg, output_stop=4500)])
        self.assertEqual(catalog.screen(row, json.dumps(data).encode())[:3], ('candidate',5,1))
        plan['target_sfreq'] = 200
        data['segments'] = [dict(seg, start_seconds=0, stop_seconds=150)]
        del data['segments'][0]['source_position']
        self.assertEqual(catalog.screen(row, json.dumps(data).encode())[:3], ('candidate_legacy',5,1))
        row['output_bytes'] = 20
        with self.assertRaises(ValueError):
            catalog.screen(row, json.dumps(data).encode())
