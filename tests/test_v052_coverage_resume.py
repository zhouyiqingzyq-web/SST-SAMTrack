"""A completed checkpoint is authoritative if coverage was written first."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from lib.train.coverage_v052 import CoverageRecorder


class Dataset:
    sequences = [SimpleNamespace(name='sample')]
    sequence_list = ['sample']

    def get_name(self):
        return 'hot2023_vis'

    def get_sequence_info(self, _):
        return {'valid': torch.ones(5, dtype=torch.bool)}


class CoverageResumeTests(unittest.TestCase):
    def test_restore_checkpoint_epoch_over_stale_newer_sidecar(self):
        with TemporaryDirectory() as directory:
            settings = SimpleNamespace(local_rank=-1, save_dir=directory,
                                       manifest_sha256='fixed-training-manifest')
            recorder = CoverageRecorder(settings, [Dataset()])
            key = 'hot2023_vis/sample'
            batch = {'sequence_key': [key],
                     'template_frame_ids': torch.tensor([[0]]),
                     'search_frame_ids': torch.tensor([[1], [2]])}
            recorder.add_batch(batch)
            recorder.finish_epoch(1)
            checkpoint_state = recorder.state_dict()
            recorder.add_batch({**batch, 'search_frame_ids': torch.tensor([[3], [4]])})
            recorder.finish_epoch(2)
            resumed = CoverageRecorder(settings, [Dataset()])
            resumed.load_state_dict(checkpoint_state, checkpoint_epoch=1)
            self.assertEqual(resumed.epochs[-1]['epoch'], 1)
            self.assertEqual(resumed.search[key], {1, 2})
            self.assertEqual(CoverageRecorder(settings, [Dataset()]).search[key], {1, 2})

    def test_reject_mismatched_epoch_or_manifest(self):
        with TemporaryDirectory() as directory:
            settings = SimpleNamespace(local_rank=-1, save_dir=directory,
                                       manifest_sha256='fixed-training-manifest')
            recorder = CoverageRecorder(settings, [Dataset()])
            recorder.add_batch({'sequence_key': ['hot2023_vis/sample'],
                                'template_frame_ids': torch.tensor([[0]]),
                                'search_frame_ids': torch.tensor([[1]])})
            recorder.finish_epoch(1)
            state = recorder.state_dict()
            with self.assertRaisesRegex(ValueError, 'epoch mismatch'):
                recorder.load_state_dict(state, checkpoint_epoch=2)
            state['manifest_sha256'] = 'other'
            with self.assertRaisesRegex(ValueError, 'manifest differs'):
                recorder.load_state_dict(state, checkpoint_epoch=1)


if __name__ == '__main__':
    unittest.main()
