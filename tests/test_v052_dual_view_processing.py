"""R2b training data contract and inherited local-view parity on one sample."""
import random
import unittest

import numpy as np
import torch

from lib.utils import TensorDict
from lib.train.data.processing import STARKProcessing
from lib.train.data import transforms as tfm
from sst_samtrack_v052.processing import DualViewProcessing


def sample():
    image = np.random.RandomState(3).rand(64, 96, 3).astype(np.float32)
    bbox = torch.tensor([31., 22., 12., 9.])
    return TensorDict({
        'template_images': [image.copy()],
        'template_anno': [bbox.clone()],
        'template_masks': [torch.zeros(64, 96)],
        'search_images': [image.copy() for _ in range(4)],
        'search_anno': [bbox.clone() for _ in range(4)],
        'search_masks': [torch.zeros(64, 96) for _ in range(4)],
    })


def processing(dual):
    common = dict(search_area_factor={'template': 2., 'search': 4.},
                  output_sz={'template': 128, 'search': 256},
                  center_jitter_factor={'template': 0., 'search': 0.3},
                  scale_jitter_factor={'template': 0., 'search': 0.1},
                  mode='sequence',
                  transform=tfm.Transform(tfm.ToTensor(),
                                          tfm.RandomHorizontalFlip_Norm(.5)))
    if dual:
        return DualViewProcessing(**common, context_side_fraction=1.,
                                  context_output_size=256)
    return STARKProcessing(**common)


class ProcessingTests(unittest.TestCase):
    def test_local_training_view_matches_inherited_processor(self):
        random.seed(81)
        torch.manual_seed(81)
        baseline = processing(False)(sample())
        random.seed(81)
        torch.manual_seed(81)
        paired = processing(True)(sample())
        self.assertTrue(bool(baseline['valid']))
        self.assertTrue(bool(paired['valid']))
        for key in ('template_images', 'template_anno', 'search_images',
                    'search_anno', 'search_att'):
            self.assertTrue(torch.equal(baseline[key], paired[key]), key)
        self.assertEqual(tuple(paired['search_context_images'].shape), (4, 3, 256, 256))
        self.assertEqual(tuple(paired['search_context_anno'].shape), (4, 4))
        self.assertEqual(tuple(paired['search_context_extent'].shape), (4, 4))
        self.assertEqual(tuple(paired['search_local_extent'].shape), (4, 4))
        self.assertTrue(torch.equal(paired['search_local_flipped'],
                                    paired['search_context_flipped']))
        self.assertTrue(bool(paired['search_context_center_inside'].all()))
        self.assertTrue(bool(paired['search_context_intersects'].all()))


if __name__ == '__main__':
    unittest.main()
