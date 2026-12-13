"""Focused contracts for the spectral-conditioned SAM2 prior adapter."""
import unittest

import torch

from sst_samtrack_v04.spectral_sam_adapter import SpectralConditionedFoundationAdapter


class SCFATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.module = SpectralConditionedFoundationAdapter()

    def test_shapes_and_parameter_count(self):
        self.assertEqual(sum(p.numel() for p in self.module.parameters()), 58497)
        for batch in (1, 2, 4):
            for length in (64, 256):
                with self.subTest(batch=batch, length=length):
                    spectral = torch.randn(batch, length, 128)
                    prior = torch.randn(batch, length, 256)
                    adapted, attention = self.module(spectral, prior, True)
                    self.assertEqual(adapted.shape, prior.shape)
                    self.assertEqual(attention.shape, (batch, length, length))
                    self.assertTrue(torch.isfinite(adapted).all())
                    self.assertTrue(torch.allclose(attention.sum(-1),
                                                   torch.ones(batch, length), atol=1e-6))

    def test_contract_and_nonfinite_inputs(self):
        spectral = torch.randn(1, 64, 128)
        prior = torch.randn(1, 64, 256)
        for wrong_s, wrong_p in ((spectral[:, :-1], prior),
                                 (spectral[..., :-1], prior),
                                 (spectral, prior[..., :-1])):
            with self.assertRaises(ValueError):
                self.module(wrong_s, wrong_p)
        spectral[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.module(spectral, prior)

    def test_spectrum_controls_attention_and_updates(self):
        spectral = torch.randn(2, 64, 128, requires_grad=True)
        prior = torch.randn(2, 64, 256)
        adapted, attention = self.module(spectral, prior, True)
        changed, other_attention = self.module(spectral + .7 * torch.randn_like(spectral),
                                               prior, True)
        self.assertGreater((attention - other_attention).abs().max().item(), 1e-5)
        self.assertGreater((adapted - changed).abs().max().item(), 1e-7)
        before = self.module.q.weight.detach().clone()
        optimizer = torch.optim.SGD(self.module.parameters(), lr=.1)
        adapted.square().mean().backward()
        self.assertGreater(spectral.grad.abs().sum().item(), 0)
        for name in ("q", "k", "v", "out"):
            layer = getattr(self.module, name)
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0, name)
        self.assertGreater(self.module.alpha.grad.abs().item(), 0)
        optimizer.step()
        self.assertFalse(torch.equal(before, self.module.q.weight))

    def test_zero_residual_is_exact_identity(self):
        spectral = torch.randn(1, 64, 128)
        prior = torch.randn(1, 64, 256)
        with torch.no_grad():
            self.module.alpha.zero_()
            self.assertTrue(torch.equal(self.module(spectral, prior), prior))

    def test_bfloat16_autocast_is_finite(self):
        spectral = torch.randn(1, 64, 128)
        prior = torch.randn(1, 64, 256)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            adapted, attention = self.module(spectral, prior, True)
        self.assertTrue(torch.isfinite(adapted).all())
        self.assertEqual(attention.dtype, torch.float32)

    def test_template_search_order_is_preserved(self):
        spectral = torch.randn(1, 320, 128)
        prior = torch.randn(1, 320, 256)
        # Distinct spatial indices reveal a swapped or reshaped Z/X boundary.
        prior[0, :, 0] = torch.arange(320)
        with torch.no_grad():
            self.module.alpha.zero_()
            joint = torch.cat((self.module(spectral[:, :64], prior[:, :64]),
                               self.module(spectral[:, 64:], prior[:, 64:])), 1)
            expanded = joint[:, None].expand(1, 2, 320, 256)
        self.assertTrue(torch.equal(joint, prior))
        self.assertTrue(torch.equal(expanded[:, 0], expanded[:, 1]))
        self.assertTrue(torch.equal(joint[0, 64:, 0], torch.arange(64, 320)))

    def test_row_major_fpn_grid_roundtrip(self):
        template = torch.arange(8 * 8).reshape(1, 1, 8, 8).expand(1, 256, 8, 8)
        search = (1000 + torch.arange(16 * 16)).reshape(1, 1, 16, 16).expand(1, 256, 16, 16)
        z = template.flatten(2).transpose(1, 2)
        x = search.flatten(2).transpose(1, 2)
        joint = torch.cat((z, x), 1)
        groups = joint[:, None].expand(1, 2, 320, 256)
        self.assertEqual(float(groups[0, 0, 3 * 8 + 5, 0]), 29)
        self.assertEqual(float(groups[0, 1, 64 + 9 * 16 + 7, 0]), 1151)
        recovered = groups[:, 0, 64:].transpose(1, 2).reshape(1, 256, 16, 16)
        self.assertTrue(torch.equal(recovered, search))


if __name__ == "__main__":
    unittest.main()
