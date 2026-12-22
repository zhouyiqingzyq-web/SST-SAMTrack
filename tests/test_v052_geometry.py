"""R1b GT-only loss geometry and gradient checks (CPU, no pretrained model)."""
import unittest

import torch

from sst_samtrack_v052.losses import (positive_cell_size_offset_loss,
                                      positive_center_heatmap)


class PositiveCellTests(unittest.TestCase):
    def test_slot_major_alignment_and_wrong_predicted_peak(self):
        # T=4, B=2; flattening in slot-major order must select each own cell.
        gt = torch.tensor([[.1 + .05 * i, .2, .12, .08] for i in range(8)])
        size = torch.zeros(8, 2, 16, 16, requires_grad=True)
        offset = torch.zeros_like(size, requires_grad=True)
        heat = positive_center_heatmap(gt, 256, 16)
        loss, count = positive_cell_size_offset_loss(size, offset, gt)
        self.assertEqual(count, 8)
        self.assertEqual(tuple(heat.shape), (8, 1, 16, 16))
        loss.backward()
        self.assertEqual(int((size.grad.abs().sum(1) > 0).sum()), 8)
        self.assertEqual(int((offset.grad.abs().sum(1) > 0).sum()), 8)
        # The independent supervision does not read a predicted score peak.
        self.assertGreater(float(loss), 0)

    def test_edge_subpixel_and_invalid(self):
        gt = torch.tensor([[.96, .95, .03, .04], [0., 0., 0., 0.],
                           [float('nan'), 0., .1, .1]])
        size = torch.zeros(3, 2, 16, 16, requires_grad=True)
        offset = torch.zeros_like(size, requires_grad=True)
        heat = positive_center_heatmap(gt, 256, 16)
        self.assertEqual(float(heat[0, 0, 15, 15]), 1.)
        self.assertEqual(float(heat[1:].sum()), 0.)
        loss, count = positive_cell_size_offset_loss(size, offset, gt)
        self.assertEqual(count, 1)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(float(offset.grad[0].abs().sum()), 0.)
        self.assertEqual(float(size.grad[1:].abs().sum()), 0.)


if __name__ == '__main__':
    unittest.main()
