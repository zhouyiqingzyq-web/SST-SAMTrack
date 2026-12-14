import torch
import unittest

from sst_samtrack_v06.usstd import USSTD, DenseCenterHead


class TestUSSTD(unittest.TestCase):
    def test_all_sources_receive_gradient_and_head_contract(self):
        torch.manual_seed(7)
        decoder = USSTD(groups=3, dropout=0)
        head = DenseCenterHead()
        visual = torch.randn(1, 3, 256, 512, requires_grad=True)
        native = torch.randn(1, 256, 128, requires_grad=True)
        vipt = torch.randn(1, 256, 128, requires_grad=True)
        sam = torch.randn(1, 256, 256, requires_grad=True)
        identity = torch.randn(1, 64, 128, requires_grad=True)
        temporal = torch.randn(1, 12, 256, requires_grad=True)
        output = head(decoder(visual, native, vipt, sam, identity, temporal),
                      torch.tensor([[.52, .48]]))
        self.assertEqual(output['score_map'].shape, (1, 1, 16, 16))
        self.assertEqual(output['pred_boxes'].shape, output['pred_boxes_gt'].shape)
        self.assertTrue(((output['offset_map'] >= 0) & (output['offset_map'] <= 1)).all())
        loss = output['score_map'].mean() + output['pred_boxes_gt'].sum()
        loss.backward()
        for source in (visual, native, vipt, sam, identity, temporal):
            self.assertIsNotNone(source.grad)
            self.assertGreater(source.grad.abs().sum(), 0)
        with self.assertRaisesRegex(ValueError, 'Hann'):
            head.decode(output, use_hann=True)


    def test_rejects_wrong_group_count(self):
        decoder = USSTD(groups=3)
        with self.assertRaisesRegex(ValueError, 'visual shape'):
            decoder(torch.zeros(1, 2, 256, 512), torch.zeros(1, 256, 128),
                    torch.zeros(1, 256, 128), torch.zeros(1, 256, 256),
                    torch.zeros(1, 64, 128))


if __name__ == '__main__':
    unittest.main()
