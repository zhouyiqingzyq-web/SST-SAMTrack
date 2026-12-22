"""Guard v0.5.2 full-data and exact-checkpoint reconstruction contracts."""
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
import unittest

from lib.config.sst_samtrack.config import cfg as base_cfg, update_config_from_file
from sst_samtrack_v052.config import (model_config_from_cfg,
                                       model_config_from_checkpoint,
                                       verify_evaluation_config)


def loaded(stem):
    cfg = deepcopy(base_cfg)
    update_config_from_file('experiments/sst_samtrack/' + stem + '.yaml', cfg)
    return cfg


class ConfigTests(unittest.TestCase):
    def test_all_independent_controls_use_full_training(self):
        for path in sorted(Path('experiments/sst_samtrack').glob('v052_*.yaml')):
            cfg = loaded(path.stem)
            self.assertEqual(cfg.DATA.PROTOCOL, 'official_full_train')
            self.assertTrue(cfg.TRAIN.TRAIN_ONLY)
            self.assertEqual(model_config_from_cfg(cfg).experiment_stage,
                             path.stem.split('_')[1])

    def test_reject_internal_split_and_wrong_checkpoint_type(self):
        cfg = loaded('v052_r0a_hot2023_full_b4')
        cfg.DATA.PROTOCOL = 'v051_internal_development'
        with self.assertRaises(ValueError):
            model_config_from_cfg(cfg)
        with self.assertRaises(ValueError):
            model_config_from_checkpoint({'net_type': 'SSTSAMTrackV051'})

    def test_exact_config_roundtrip_and_eval_guard(self):
        cfg = loaded('v052_r1b_hot2023_full_b4')
        config = model_config_from_cfg(cfg)
        saved = {'net_type': 'SSTSAMTrackV052', 'net': {},
                 'sst_samtrack': {'model_config': asdict(config)}}
        verify_evaluation_config(model_config_from_checkpoint(saved), cfg)
        with self.assertRaisesRegex(ValueError, 'dense_size_offset_weight'):
            verify_evaluation_config(replace(config, dense_size_offset_weight=0), cfg)
        del saved['sst_samtrack']['model_config']['experiment_stage']
        with self.assertRaisesRegex(ValueError, 'experiment_stage'):
            model_config_from_checkpoint(saved)

    def test_pre_r2b_checkpoint_inactive_context_default(self):
        cfg = loaded('v052_r0a_hot2023_full_b4')
        legacy = asdict(model_config_from_cfg(cfg))
        del legacy['context_side_fraction']
        saved = {'net_type': 'SSTSAMTrackV052', 'net': {},
                 'sst_samtrack': {'model_config': legacy}}
        verify_evaluation_config(model_config_from_checkpoint(saved), cfg)
        legacy['experiment_stage'] = 'r2b'
        with self.assertRaisesRegex(ValueError, 'context_side_fraction'):
            model_config_from_checkpoint(saved)


if __name__ == '__main__':
    unittest.main()
