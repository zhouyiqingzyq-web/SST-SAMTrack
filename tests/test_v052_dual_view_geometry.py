"""R2b coordinate checks; these do not assert learned tracking accuracy."""
import unittest

import torch

from sst_samtrack_v052.dual_view_geometry import (
    align_local_to_context, box_crop_to_image, box_image_to_crop,
    fixed_context_extent, image_grid_in_crop, sample_fixed_context)
from sst_samtrack_v052.dual_view_fusion import TemplateConditionedWideFusion


class DualViewGeometryTests(unittest.TestCase):
    def test_wide_only_region_keeps_a_dense_prediction_cell(self):
        local = torch.ones(1, 1, 4, 4, requires_grad=True)
        local_extent = torch.tensor([[.25, .25, .75, .75]])
        wide_extent = torch.tensor([[0., 0., 1., 1.]])
        aligned, available = align_local_to_context(local, local_extent,
                                                     wide_extent, (4, 4))
        self.assertEqual(aligned.shape, (1, 1, 4, 4))
        self.assertEqual(int(available.sum()), 4)
        self.assertEqual(float(aligned[0, 0, 0, 0]), 0.)
        self.assertGreater(float(aligned[0, 0, 1, 1]), 0.)
        # A target centre at (0.125, 0.125) lies on the wide grid while
        # entirely outside the local extent. Its common-grid label survives.
        target = torch.tensor([[.08, .08, .17, .17]])
        common = box_image_to_crop(target, wide_extent)
        self.assertTrue(torch.equal(box_crop_to_image(common, wide_extent), target))
        self.assertFalse(bool(available[0, 0, 0, 0]))
        aligned.sum().backward()
        self.assertGreater(float(local.grad.abs().sum()), 0.)

    def test_extent_roundtrip_padding_and_non_square_grid(self):
        extent = torch.tensor([[-.2, .1, .8, 1.1], [.1, -.3, 1.1, .7]])
        image_box = torch.tensor([[.2, .2, .3, .4], [.8, .1, .9, .2]])
        crop_box = box_image_to_crop(image_box, extent)
        self.assertTrue(torch.allclose(box_crop_to_image(crop_box, extent), image_box,
                                       atol=1e-7))
        centres = image_grid_in_crop(extent, (3, 5))
        self.assertEqual(centres.shape, (2, 3, 5, 2))
        self.assertLess(float(centres[0, 0, 0, 0]), 0.)

    def test_source_padding_mask_excludes_invalid_local_pixels(self):
        local = torch.ones(1, 2, 4, 4)
        extent = torch.tensor([[0., 0., 1., 1.]])
        valid = torch.ones(1, 1, 4, 4)
        valid[:, :, :2] = 0
        aligned, available = align_local_to_context(local, extent, extent,
                                                     (4, 4), valid)
        self.assertEqual(int(available.sum()), 8)
        self.assertEqual(float(aligned[:, :, :2].abs().sum()), 0.)
        self.assertEqual(float(aligned[:, :, 2:].sum()), 16.)

    def test_fixed_context_ignores_previous_box_size_and_exposes_padding(self):
        image = torch.ones(1, 3, 10, 20, requires_grad=True)
        centre = torch.tensor([[1., 1.]])
        view, extent, observed = sample_fixed_context(image, centre, 6, .6)
        self.assertEqual(view.shape, (1, 3, 6, 6))
        self.assertEqual(observed.shape, (1, 1, 6, 6))
        self.assertLess(int(observed.sum()), 36)
        self.assertGreater(int(observed.sum()), 0)
        self.assertEqual(float(view[:, :, ~observed[0, 0]].abs().sum()), 0.)
        self.assertTrue(torch.equal(extent, fixed_context_extent(centre, (10, 20), .6)))
        # Previous boxes with the same centre and different sizes supply the
        # same context crop; only their centre enters this function.
        narrow_previous = torch.tensor([[0.5, 0.5, 1.5, 1.5]])
        wide_previous = torch.tensor([[-3., -3., 5., 5.]])
        centres = (narrow_previous[:, :2] + narrow_previous[:, 2:]) / 2
        centres_wide = (wide_previous[:, :2] + wide_previous[:, 2:]) / 2
        self.assertTrue(torch.equal(fixed_context_extent(centres, (10, 20), .6),
                                    fixed_context_extent(centres_wide, (10, 20), .6)))
        view.sum().backward()
        self.assertGreater(float(image.grad.abs().sum()), 0.)

    def test_wide_only_cells_preserve_template_and_native_gradients(self):
        torch.manual_seed(7)
        fusion = TemplateConditionedWideFusion(native_dim=8, local_dim=16,
                                               inner_dim=32, output_dim=16, heads=4)
        wide = torch.randn(1, 16, 8, requires_grad=True)
        template = torch.randn(1, 4, 8, requires_grad=True)
        local = torch.randn(1, 16, 4, 4, requires_grad=True)
        local_extent = torch.tensor([[.25, .25, .75, .75]])
        wide_extent = torch.tensor([[0., 0., 1., 1.]])
        output, available = fusion(wide, template, local,
                                   local_extent, wide_extent)
        self.assertEqual(output.shape, (1, 16, 4, 4))
        self.assertFalse(bool(available[0, 0, 0, 0]))
        output[0, :, 0, 0].square().sum().backward(retain_graph=True)
        self.assertGreater(float(wide.grad.abs().sum()), 0.)
        self.assertGreater(float(template.grad.abs().sum()), 0.)
        self.assertTrue(local.grad is None or float(local.grad.abs().sum()) == 0.)
        fusion.zero_grad(set_to_none=True)
        wide.grad = template.grad = local.grad = None
        output[0, :, 1, 1].square().sum().backward()
        self.assertGreater(float(local.grad.abs().sum()), 0.)

    def test_wide_padding_and_template_mask(self):
        fusion = TemplateConditionedWideFusion(native_dim=8, local_dim=16,
                                               inner_dim=32, output_dim=16, heads=4)
        wide = torch.randn(1, 16, 8)
        template = torch.randn(1, 4, 8)
        local = torch.randn(1, 16, 4, 4)
        extent = torch.tensor([[0., 0., 1., 1.]])
        wide_valid = torch.ones(1, 1, 4, 4, dtype=torch.bool)
        wide_valid[:, :, 0, 0] = False
        template_valid = torch.tensor([[True, True, False, False]])
        output, _ = fusion(wide, template, local, extent, extent,
                           wide_valid=wide_valid, template_valid=template_valid)
        self.assertEqual(float(output[:, :, 0, 0].abs().sum()), 0.)
        self.assertTrue(bool(torch.isfinite(output).all()))
        with self.assertRaisesRegex(ValueError, 'observed spatial token'):
            fusion(wide, template, local, extent, extent,
                   template_valid=torch.zeros_like(template_valid))

    def test_independent_crop_flips_preserve_image_alignment(self):
        local = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
        local_extent = torch.tensor([[.25, .25, .75, .75]])
        wide_extent = torch.tensor([[0., 0., 1., 1.]])
        original, _ = align_local_to_context(local, local_extent, wide_extent, (4, 4))
        local_only, _ = align_local_to_context(
            local.flip(-1), local_extent, wide_extent, (4, 4),
            local_flipped=torch.tensor([True]))
        both, _ = align_local_to_context(
            local.flip(-1), local_extent, wide_extent, (4, 4),
            local_flipped=torch.tensor([True]),
            context_flipped=torch.tensor([True]))
        self.assertTrue(torch.allclose(local_only, original, atol=1e-6))
        self.assertTrue(torch.allclose(both, original.flip(-1), atol=1e-6))


if __name__ == '__main__':
    unittest.main()
