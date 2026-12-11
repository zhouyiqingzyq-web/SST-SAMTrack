import numpy as np
import pytest
import torch

from lib.models.layers.head import CenterPredictor
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
from sst_samtrack.data import sample_baseline_crop
from sst_samtrack.head import CenterHead, center_loss


@pytest.mark.parametrize("bands", [15, 16, 25])
def test_native_crop_matches_inherited_csstrack(bands):
    image = torch.arange(bands * 31 * 37, dtype=torch.float32).reshape(bands, 31, 37)
    box = torch.tensor([1., 2., 10., 11.])
    crop, extent, factor, padding = sample_baseline_crop(image, box, 64, 4.)
    expected, expected_factor, expected_padding = sample_target(
        image.permute(1, 2, 0).numpy(), [1., 2., 9., 9.], 4., output_sz=64)
    np.testing.assert_array_equal(crop.permute(1, 2, 0).numpy(), expected)
    np.testing.assert_array_equal(padding.numpy(), expected_padding)
    assert factor == expected_factor
    assert torch.allclose(extent, torch.tensor([-12 / 37, -12 / 31, 24 / 37, 24 / 31]))


def test_head_adapter_uses_original_hann_decode_and_loss():
    torch.manual_seed(7)
    head = CenterHead(dim=32, hidden=32, feat_sz=4).eval()
    assert isinstance(head.predictor, CenterPredictor)
    image = torch.randn(2, 32, 4, 4)
    output = head(image)
    original = head.predictor(image)
    for name, value in zip(("score_map", "pred_boxes", "size_map", "offset_map"), original):
        assert torch.equal(output[name], value)
    window = hann2d(torch.tensor([4, 4]))
    expected = head.predictor.cal_bbox(output["score_map"] * window,
                                        output["size_map"], output["offset_map"])
    assert torch.equal(head.decode(output), expected)
    target = torch.tensor([[.2, .2, .8, .8], [.1, .1, .7, .7]])
    loss, parts = center_loss(output, target)
    assert torch.isfinite(loss) and set(parts) == {"giou", "l1", "location", "iou"}
    loss.backward()
    assert head.predictor.conv5_ctr.weight.grad is not None
