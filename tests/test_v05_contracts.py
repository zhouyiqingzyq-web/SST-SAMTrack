import torch

from sst_samtrack_v05.fusion import PredictionFusion
from sst_samtrack_v05.group_temporal import GroupHistory, GroupTemporalDecoder
from sst_samtrack_v05.spectral_matching import SpectralMatcher


def inputs(batch=2, slots=4):
    torch.manual_seed(42)
    groups = torch.randn(batch, slots, 2, 256, 512)
    spectral = torch.randn(batch, slots, 256, 128)
    condition = torch.randn(batch, 128)
    ids = torch.tensor([[2, 8, 8, 20], [4, 9, 12, 18]])[:batch, :slots]
    return groups, spectral, condition, ids


def test_fusion_identity_and_gradient():
    groups, spectral, _, _ = inputs(1, 1)
    base = torch.randn(1, 1, 256, 512)
    assert torch.equal(PredictionFusion('weighted')(base, groups, spectral), base)
    module = PredictionFusion('concat_residual')
    changed = module(base, groups, spectral)
    assert (changed - base).abs().max() > 0
    changed.sum().backward()
    assert module.eta.grad is not None and module.eta.grad.abs().sum() > 0


def test_sparse_frame_causality_and_online_equivalence():
    groups, spectral, condition, ids = inputs()
    decoder = GroupTemporalDecoder(context_drop=0).eval()
    with torch.no_grad():
        parallel, _, _ = decoder.joint(groups, spectral, condition, ids)
        assert torch.equal(parallel[:, 0], groups[:, 0])
        # Duplicate frame 8 cannot enter the third slot's history.
        duplicate_changed = groups.clone()
        duplicate_changed[0, 1] += 5
        duplicate_result, _, _ = decoder.joint(duplicate_changed, spectral, condition, ids)
        assert torch.allclose(parallel[0, 2], duplicate_result[0, 2], atol=1e-6)
        perturbed = groups.clone()
        perturbed[:, 3] += 4
        revised, _, _ = decoder.joint(perturbed, spectral, condition, ids)
        assert torch.allclose(parallel[:, :3], revised[:, :3], atol=1e-6)
        history = GroupHistory()
        for slot in range(4):
            step, tokens, _ = decoder.online(groups[:, slot], spectral[:, slot],
                                              condition, history, ids[:, slot])
            assert torch.allclose(step, parallel[:, slot], atol=1e-5)
            history = decoder.append(history, tokens, ids[:, slot])


def test_sample_isolation_and_match_gradient():
    groups, spectral, condition, ids = inputs()
    decoder = GroupTemporalDecoder(context_drop=0).eval()
    with torch.no_grad():
        baseline, _, _ = decoder.joint(groups, spectral, condition, ids)
        changed = groups.clone()
        changed[1] *= 10
        revised, _, _ = decoder.joint(changed, spectral, condition, ids)
        assert torch.allclose(baseline[0], revised[0], atol=1e-6)
    feature = torch.randn(2, 4, 256, 512, requires_grad=True)
    template = torch.randn(2, 4, 64, 128, requires_grad=True)
    search = spectral.clone().requires_grad_()
    output, response = SpectralMatcher()(feature, template, search)
    assert response.shape == (2, 4, 256)
    output.square().mean().backward()
    assert template.grad is not None and torch.isfinite(template.grad).all()
    assert search.grad is not None and torch.isfinite(search.grad).all()
