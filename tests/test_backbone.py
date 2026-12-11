import os
import torch
from sst_samtrack.backbone import SAM2StageEncoder
from sst_samtrack.model import SSTSAMTrack, ModelConfig


def test_stage_wrapper_parity():
    root = os.environ.get("SAM2_ROOT")
    if not root:
        import pytest
        pytest.skip("SAM2_ROOT not set")
    torch.manual_seed(3)
    model = SAM2StageEncoder(root, variant="tiny", bssi=False).eval()
    x = torch.rand(1, 3, 128, 128)
    spectral = tuple(torch.rand(1, 128, s, s) for s in (32, 16, 8, 4))
    with torch.no_grad():
        expected = model.original_encoder(x)
        _, _, actual = model(x, spectral)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))


def test_step_clip_same_single_search():
    root = os.environ.get("SAM2_ROOT")
    if not root:
        import pytest
        pytest.skip("SAM2_ROOT not set")
    torch.manual_seed(4)
    model = SSTSAMTrack(ModelConfig(sam2_root=root, variant="tiny", c_max=25)).eval()
    template = torch.rand(1, 25, 128, 128)
    search = torch.rand(1, 25, 256, 256)
    mask = torch.zeros(1, 25, dtype=torch.bool); mask[:, :15] = True
    domain = torch.zeros(1, dtype=torch.long)
    box = torch.tensor([[.25, .25, .75, .75]])
    frame_id = torch.tensor([1])
    with torch.no_grad():
        state, history = model.encode_template(template, box, mask, domain)
        step, _ = model.forward_step(search, state, history, mask, domain, frame_id)
        clip = model.forward_clip(template, search[:, None], box, mask, domain, frame_id[:, None])[0]
    assert torch.allclose(step["score_map"], clip["score_map"], atol=1e-6)
    assert torch.allclose(step["pred_boxes"], clip["pred_boxes"], atol=1e-6)


def test_four_search_joint_head_updates_bn_once():
    root = os.environ.get("SAM2_ROOT")
    if not root:
        import pytest
        pytest.skip("SAM2_ROOT not set")
    torch.manual_seed(8)
    model = SSTSAMTrack(ModelConfig(sam2_root=root, variant="tiny", c_max=25,
                                    context_drop=0)).train()
    template = torch.rand(1, 25, 128, 128)
    searches = torch.rand(1, 4, 25, 256, 256)
    mask = torch.zeros(1, 25, dtype=torch.bool); mask[:, :16] = True
    domain = torch.zeros(1, dtype=torch.long)
    box = torch.tensor([[.25, .25, .75, .75]])
    bn = model.head.predictor.conv1_ctr[1]
    before = bn.num_batches_tracked.item()
    out = model.forward_clip(template, searches, box, mask, domain, frame_ids=None)
    assert len(out) == 4 and all(item["pred_boxes"].shape == (1, 4) for item in out)
    assert bn.num_batches_tracked.item() == before + 1
