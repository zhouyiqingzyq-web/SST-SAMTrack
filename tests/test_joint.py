import pytest
import torch
from sst_samtrack.temporal import SCTM, MemoryEntry


def inputs(t=4, batch=2):
    torch.manual_seed(10)
    visual = torch.randn(batch, t, 32, 3, 3)
    spectral = torch.randn(batch, t, 16, 3, 3)
    contexts = torch.randn(batch, t, 4, 32, requires_grad=True)
    spectral_contexts = torch.randn(batch, t, 4, 16, requires_grad=True)
    anchor = MemoryEntry(torch.randn(batch, 4, 32), torch.randn(batch, 4, 16),
                         torch.zeros(batch, 4), torch.full((batch,), -1),
                         torch.ones(batch, dtype=torch.bool))
    return visual, spectral, contexts, spectral_contexts, anchor


@pytest.mark.parametrize("count", [1, 2, 4])
def test_joint_search_counts_and_gradients(count):
    visual, spectral, contexts, spectral_contexts, anchor = inputs(t=count)
    net = SCTM(dim=32, spectral_dim=16, heads=4).train()
    out = net.forward_joint(visual, spectral, anchor, contexts, spectral_contexts,
                            frame_ids=None, context_drop=0)
    assert out.shape == visual.shape and torch.isfinite(out).all()
    out.square().mean().backward()
    if count > 1:
        assert contexts.grad is not None and contexts.grad.abs().sum() > 0
        assert spectral_contexts.grad is not None and spectral_contexts.grad.abs().sum() > 0
    assert net.gamma.grad is not None and torch.isfinite(net.gamma.grad)


def test_permutation_self_exclusion_duplicate_and_batch_isolation():
    visual, spectral, contexts, spectral_contexts, anchor = inputs()
    net = SCTM(dim=32, spectral_dim=16, heads=4).eval()
    order = torch.tensor([2, 0, 3, 1])
    with torch.no_grad():
        original = net.forward_joint(visual, spectral, anchor, contexts, spectral_contexts, context_drop=0)
        permuted = net.forward_joint(visual[:, order], spectral[:, order], anchor,
                                     contexts[:, order], spectral_contexts[:, order], context_drop=0)
        assert torch.allclose(permuted, original[:, order], atol=1e-6)
        modified = contexts.clone(); modified[:, 0] += 100
        own = net.forward_joint(visual, spectral, anchor, modified, spectral_contexts, context_drop=0)
        assert torch.allclose(own[:, 0], original[:, 0], atol=1e-6)
        mixed = contexts.clone(); mixed[1] += 100
        isolated = net.forward_joint(visual, spectral, anchor, mixed, spectral_contexts, context_drop=0)
        assert torch.allclose(isolated[0], original[0], atol=1e-6)
        ids = torch.tensor([[4, 2, 4, 1], [7, 5, 7, 3]])
        repeated = net.forward_joint(visual, spectral, anchor, contexts, spectral_contexts, ids, context_drop=0)
        changed = contexts.clone(); changed[:, 2] += 100
        repeated_changed = net.forward_joint(visual, spectral, anchor, changed, spectral_contexts, ids, context_drop=0)
        assert torch.allclose(repeated[:, 0], repeated_changed[:, 0], atol=1e-6)


def test_parallel_causal_requires_ids_and_blocks_future():
    visual, spectral, contexts, spectral_contexts, anchor = inputs()
    net = SCTM(dim=32, spectral_dim=16, heads=4).eval()
    with pytest.raises(ValueError):
        net.forward_joint(visual, spectral, anchor, contexts, spectral_contexts, mode="parallel_causal")
    ids = torch.tensor([[5, 1, 4, 2], [5, 1, 4, 2]])
    with torch.no_grad():
        first = net.forward_joint(visual, spectral, anchor, contexts, spectral_contexts, ids,
                                  mode="parallel_causal")
        changed = contexts.clone(); changed[:, 0] += 100
        second = net.forward_joint(visual, spectral, anchor, changed, spectral_contexts, ids,
                                   mode="parallel_causal")
        assert torch.allclose(first[:, 1], second[:, 1], atol=1e-6)
