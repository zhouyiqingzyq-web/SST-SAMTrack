import unittest

import torch

from sst_samtrack_v06.nsra import DynamicBandSelector


class TestNSRA(unittest.TestCase):
    def test_three_domains_padding_and_gradients(self):
        torch.manual_seed(3)
        module = DynamicBandSelector()
        z = torch.rand(3, 25, 32, 32)
        x = torch.rand(3, 25, 64, 64)
        mask = torch.arange(25)[None] < torch.tensor([15, 16, 25])[:, None]
        domain = torch.tensor([0, 1, 2])
        result = module(z, x, mask, domain)
        self.assertEqual(result.hivit_indices.shape, (3, 3, 3))
        self.assertEqual(result.sam_indices.shape, (3, 3))
        self.assertEqual(result.hivit_search.shape, (3, 3, 3, 64, 64))
        self.assertEqual(result.sam_search.shape, (3, 3, 64, 64))
        self.assertEqual(result.hivit_context_x.shape, (3, 16, 128))
        self.assertTrue(all(torch.unique(row).numel() == 9 for row in result.hivit_indices.flatten(1)))
        self.assertTrue(mask.gather(1, result.hivit_indices.flatten(1)).all())
        changed = x.clone()
        changed[0, 15:] = 1000
        changed[1, 16:] = -1000
        again = module(z, changed, mask, domain)
        self.assertTrue(torch.equal(result.hivit_indices, again.hivit_indices))
        self.assertTrue(torch.equal(result.sam_indices, again.sam_indices))
        self.assertTrue(torch.allclose(result.hivit_context_x, again.hivit_context_x))
        self.assertTrue(torch.allclose(result.sam_context_x, again.sam_context_x))
        result.cg_loss.backward(retain_graph=True)
        self.assertGreater(module.hivit.attn.in_proj_weight.grad.abs().sum(), 0)
        self.assertGreater(module.sam.attn.in_proj_weight.grad.abs().sum(), 0)
        module.zero_grad(set_to_none=True)
        (result.hivit_context_x.square().mean() + result.sam_context_x.square().mean()).backward()
        self.assertGreater(module.hivit.attn.in_proj_weight.grad.abs().sum(), 0)
        self.assertGreater(module.sam.attn.in_proj_weight.grad.abs().sum(), 0)

    def test_fewer_than_nine_bands_is_rejected(self):
        module = DynamicBandSelector()
        with self.assertRaisesRegex(ValueError, 'nine valid'):
            module(torch.zeros(1,25,32,32), torch.zeros(1,25,64,64),
                   torch.arange(25)[None] < 8, torch.tensor([0]))

    def test_pair_conditioned_groups_can_change(self):
        torch.manual_seed(3)
        module = DynamicBandSelector().eval()
        template = torch.rand(1,25,32,32)
        mask = torch.ones(1,25,dtype=torch.bool)
        signatures = set()
        with torch.no_grad():
            for index in range(12):
                search = torch.rand(1,25,64,64) * (.2 if index % 2 else 1.)
                result = module(template, search, mask, torch.tensor([2]))
                signatures.add((tuple(result.hivit_indices.flatten().tolist()),
                                tuple(result.sam_indices.flatten().tolist())))
        self.assertGreater(len(signatures), 1)


if __name__ == '__main__':
    unittest.main()
