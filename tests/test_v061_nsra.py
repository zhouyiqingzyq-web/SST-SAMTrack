import unittest

import torch
from torch.nn import functional as F

from sst_samtrack_v061.nsra import CSSDynamicBandSelector


class TestCSSSelector(unittest.TestCase):
    def test_projection_gap_forward_and_backward_equivalence(self):
        torch.manual_seed(11)
        projection = torch.nn.Conv2d(16, 16 * 32, 1)
        x = torch.randn(2, 16, 8, 8, requires_grad=True)
        direct = F.adaptive_avg_pool2d(projection(x), 1)
        swapped = projection(F.adaptive_avg_pool2d(x, 1))
        self.assertTrue(torch.allclose(direct, swapped, atol=1e-6))
        grad = torch.randn_like(direct)
        g0 = torch.autograd.grad(direct, (x, projection.weight, projection.bias), grad,
                                 retain_graph=True)
        g1 = torch.autograd.grad(swapped, (x, projection.weight, projection.bias), grad)
        for a, b in zip(g0, g1):
            self.assertTrue(torch.allclose(a, b, atol=2e-6))

    def test_mixed_domain_padding_groups_and_gradients(self):
        torch.manual_seed(3)
        module = CSSDynamicBandSelector()
        z = torch.rand(3, 25, 32, 32)
        x = torch.rand(3, 25, 64, 64)
        mask = torch.arange(25)[None] < torch.tensor([15, 16, 25])[:, None]
        # The 16-band sample has an interior gap and a later valid band.
        mask[1, 4], mask[1, 20] = False, True
        domain = torch.tensor([0, 1, 2])
        result = module(z, x, mask, domain)
        self.assertEqual(result.hivit_indices.shape, (3, 3, 3))
        self.assertEqual(result.sam_indices.shape, (3, 3))
        selected = torch.cat((result.hivit_indices.flatten(1), result.sam_indices), 1)
        self.assertTrue(mask.gather(1, selected).all())
        for row in selected:
            self.assertEqual(torch.unique(row).numel(), 12)
        self.assertTrue(torch.isfinite(result.cg_loss))
        self.assertEqual(result.hivit_context_x.shape, (3, 16, 128))
        modified = x.clone().masked_fill(~mask[..., None, None], 1e4)
        again = module(z, modified, mask, domain)
        self.assertTrue(torch.equal(selected, torch.cat(
            (again.hivit_indices.flatten(1), again.sam_indices), 1)))
        self.assertTrue(torch.allclose(result.hivit_context_x, again.hivit_context_x))
        result.cg_loss.backward(retain_graph=True)
        self.assertGreater(module.mhsa.in_proj_weight.grad.abs().sum(), 0)
        module.zero_grad(set_to_none=True)
        # CG_WEIGHT=0: a downstream localization path still trains the
        # shared correlation network through continuous context.
        (result.hivit_context_x.square().mean() +
         result.sam_context_x.square().mean()).backward()
        self.assertGreater(module.mhsa.in_proj_weight.grad.abs().sum(), 0)

    def test_zero_input_is_finite(self):
        module = CSSDynamicBandSelector()
        mask = torch.arange(25)[None] < 15
        output = module(torch.zeros(1, 25, 32, 32), torch.zeros(1, 25, 64, 64),
                        mask, torch.zeros(1, dtype=torch.long))
        self.assertTrue(torch.isfinite(output.cg_loss))
        self.assertEqual(output.cg_loss.item(), 0)

    def test_search_condition_can_change_shared_groups(self):
        torch.manual_seed(13)
        module = CSSDynamicBandSelector().eval()
        template = torch.rand(1, 25, 32, 32)
        mask = torch.ones(1, 25, dtype=torch.bool)
        orders = set()
        with torch.no_grad():
            for _ in range(16):
                search = torch.rand(1, 25, 64, 64)
                output = module(template, search, mask, torch.tensor([2]))
                orders.add(tuple(torch.cat((output.hivit_indices.flatten(1),
                                            output.sam_indices), 1).flatten().tolist()))
        self.assertGreater(len(orders), 1)


if __name__ == '__main__':
    unittest.main()
