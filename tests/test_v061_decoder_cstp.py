import unittest

import torch

from sst_samtrack_v061.structures import FeaturePack
from sst_samtrack_v061.decoder import ProgressiveUSSTD
from sst_samtrack_v061.cstp import EnhancedCSTP


def sample_pack():
    def rand(*shape):
        return torch.randn(*shape, requires_grad=True)
    return FeaturePack(
        rand(1, 3, 256, 512), rand(1, 256, 128), rand(1, 256, 128),
        rand(1, 256, 256), rand(1, 64, 128), rand(1, 3, 64, 512),
        rand(1, 64, 128), rand(1, 64, 256),
        torch.tensor([[[0, 1, 2], [3, 4, 5], [6, 7, 8]]]),
        torch.tensor([[9, 10, 11]]))


class TestDecoderCSTP(unittest.TestCase):
    def test_six_progressive_layers_use_all_sources(self):
        torch.manual_seed(17)
        pack = sample_pack()
        temporal = torch.randn(1, 12, 256, requires_grad=True)
        model = ProgressiveUSSTD(dropout=0).eval()
        output, stages = model(pack, temporal, return_stages=True)
        self.assertEqual([x.shape for x in stages], [(1, 256, 256)] * 3)
        self.assertEqual(len({layer.linear1.weight.data_ptr() for layer in model.layers}), 6)
        output.square().mean().backward()
        for name in ('hivit_search', 'native_search', 'vipt_search', 'sam_search',
                     'native_template', 'hivit_template', 'vipt_template', 'sam_template'):
            self.assertGreater(getattr(pack, name).grad.abs().sum(), 0, name)
        self.assertGreater(temporal.grad.abs().sum(), 0)
        for index, layer in enumerate(model.layers):
            self.assertGreater(layer.multihead_attn.in_proj_weight.grad.abs().sum(), 0, index)

    def test_alignment_and_uniform_decoder_gradients(self):
        torch.manual_seed(9)
        pack = sample_pack()
        temporal = torch.randn(1, 12, 256, requires_grad=True)
        model = ProgressiveUSSTD(stage_depths=(1, 0, 0), dropout=0,
                                 mode='uniform').eval()
        output, stages = model(pack, temporal, return_stages=True)
        self.assertEqual(output.shape, (1, 256, 256))
        self.assertEqual(len(stages), 3)
        output.square().mean().backward()
        for name in ('hivit_search', 'native_search', 'vipt_search', 'sam_search',
                     'native_template', 'hivit_template', 'vipt_template', 'sam_template'):
            self.assertGreater(getattr(pack, name).grad.abs().sum(), 0, name)
        self.assertGreater(temporal.grad.abs().sum(), 0)
        self.assertGreater(model.align.band_embed.weight.grad[9:12].abs().sum(), 0)

    def test_enhanced_cstp_causal_cross_step_gradient(self):
        torch.manual_seed(4)
        aligner = ProgressiveUSSTD(stage_depths=(1, 0, 0), dropout=0).align
        model = EnhancedCSTP(dropout=0).eval()
        first, second = sample_pack(), sample_pack()
        second.hivit_indices = torch.tensor([[[8, 7, 6], [5, 4, 3], [2, 1, 0]]])
        second.sam_indices = torch.tensor([[11, 10, 9]])
        previous = model.init_state(first.native_template)
        one = model.step(aligner(first, previous), previous)
        two = model.step(aligner(second, one), one)
        self.assertEqual(two.shape, (1, 12, 256))
        two.square().mean().backward()
        self.assertGreater(first.hivit_search.grad.abs().sum(), 0)
        self.assertGreater(first.native_search.grad.abs().sum(), 0)
        self.assertGreater(second.sam_search.grad.abs().sum(), 0)
        self.assertGreater(second.sam_template.grad.abs().sum(), 0)


if __name__ == '__main__':
    unittest.main()
