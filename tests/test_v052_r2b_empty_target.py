"""Wide-context miss must train an empty location map without false box GT."""
from copy import deepcopy
import unittest

import torch
from torch.nn.functional import l1_loss

from lib.config.sst_samtrack.config import cfg as base_cfg, update_config_from_file
from lib.train.actors.sst_samtrack import SSTSAMTrackActor
from lib.utils.box_ops import giou_loss
from lib.utils.focal_loss import FocalLoss


class EmptyTargetTests(unittest.TestCase):
    def test_all_targets_outside_context_have_finite_location_only_loss(self):
        cfg = deepcopy(base_cfg)
        update_config_from_file('experiments/sst_samtrack/v052_r2b_hot2023_full_b4.yaml', cfg)
        actor = SSTSAMTrackActor(None,
                                 {'giou': giou_loss, 'l1': l1_loss,
                                  'focal': FocalLoss()},
                                 {'giou': 2., 'l1': 5., 'focal': 1.},
                                 None, cfg)
        score = torch.full((2, 1, 16, 16), .2, requires_grad=True)
        boxes = torch.full((2, 1, 4), .5, requires_grad=True)
        pred = {'score_map': score, 'pred_boxes': boxes,
                'size_map': torch.full((2, 2, 16, 16), .2),
                'offset_map': torch.full((2, 2, 16, 16), .2)}
        gt = {'search_context_anno': torch.tensor([[2., 2., .2, .2],
                                                   [-2., -2., .2, .2]]),
              'search_context_center_inside': torch.tensor([False, False])}
        loss, status = actor.compute_losses(pred, gt)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertEqual(status['Loss/giou'], 0.)
        self.assertEqual(status['Loss/l1'], 0.)
        loss.backward()
        self.assertGreater(float(score.grad.abs().sum()), 0.)
        self.assertEqual(float(boxes.grad.abs().sum()), 0.)


if __name__ == '__main__':
    unittest.main()
