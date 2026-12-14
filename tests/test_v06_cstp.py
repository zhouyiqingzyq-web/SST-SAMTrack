import unittest

import torch

from sst_samtrack_v06.cstp import CSTP


class TestCSTP(unittest.TestCase):
    def test_causal_state_and_cross_step_gradient(self):
        torch.manual_seed(5)
        model = CSTP().eval()
        identity = torch.randn(1,64,128)
        spectral = torch.randn(1,256,128)
        sam = torch.randn(1,256,256)
        indices = torch.tensor([[[0,1,2],[3,4,5],[6,7,8]]])
        visual = [torch.randn(1,3,256,512, requires_grad=True) for _ in range(3)]
        first = model.step(visual[0], spectral, sam, identity, indices, model.init_state(identity))
        second = model.step(visual[1], spectral, sam, identity, indices, first)
        third = model.step(visual[2], spectral, sam, identity, indices, second)
        self.assertEqual(third.shape, (1,12,256))
        third.square().mean().backward()
        self.assertGreater(visual[0].grad.abs().sum(), 0)
        self.assertGreater(visual[1].grad.abs().sum(), 0)
        self.assertGreater(visual[2].grad.abs().sum(), 0)
        with torch.no_grad():
            changed_future = model.step(visual[2] + 100, spectral, sam, identity, indices, second)
        self.assertFalse(torch.equal(third, changed_future))


if __name__ == '__main__':
    unittest.main()
