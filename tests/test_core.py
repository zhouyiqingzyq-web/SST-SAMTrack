import torch
from sst_samtrack.spectral import TCSA
from sst_samtrack.temporal import SCTM, HistoryState, make_entry
from sst_samtrack.geometry import crop_to_image, image_to_crop, roi_grid_pool


def test_spectral_padding_and_target_condition():
    torch.manual_seed(1)
    net = TCSA(c_max=25, dim=32)
    x = torch.rand(2, 25, 32, 32)
    mask = torch.zeros(2, 25, dtype=torch.bool)
    mask[0, :15] = True; mask[1, :16] = True
    domain = torch.tensor([0, 1])
    box = torch.tensor([[.2, .2, .5, .5], [.3, .3, .7, .7]])
    state = net.encode_template(x, box, mask, domain)
    a = net.forward_search(x, state, mask, domain)
    x[:, 16:] = torch.randn_like(x[:, 16:]) * 100
    x[0, 15] = 100
    b = net.forward_search(x, state, mask, domain)
    assert torch.allclose(a.projected, b.projected, atol=1e-6)
    assert torch.allclose(a.pyramid[0], b.pyramid[0], atol=1e-6)
    swapped = net.encode_template(torch.flip(x, (-1,)), box, mask, domain)
    c = net.forward_search(x, swapped, mask, domain)
    assert not torch.allclose(b.projected, c.projected)


def test_temporal_causality_and_memory_bound():
    torch.manual_seed(2)
    visual = torch.rand(2, 32, 4, 4)
    spectral = torch.rand(2, 16, 4, 4)
    box = torch.tensor([[.2, .2, .8, .8], [.2, .2, .8, .8]])
    anchor = make_entry(visual, spectral, box, box, torch.full((2,), -1))
    history = HistoryState(anchor)
    for i in range(8):
        history = history.append(make_entry(visual, spectral, box, box, torch.full((2,), i)), 4)
    assert len(history.recent) == 4
    assert history.anchor is anchor
    net = SCTM(dim=32, spectral_dim=16, heads=4)
    out = net(visual, spectral, history, torch.tensor([8, 8]))
    assert torch.isfinite(out).all()
    future = make_entry(torch.randn_like(visual), torch.randn_like(spectral), box, box, torch.tensor([99, 99]))
    out2 = net(visual, spectral, history.append(future, 5), torch.tensor([8, 8]))
    assert torch.allclose(out, out2, atol=1e-6)
    out.mean().backward()
    assert net.gamma.grad is not None and torch.isfinite(net.gamma.grad)
    empty = HistoryState(make_entry(visual, spectral, box, box, torch.tensor([99, 99])))
    assert torch.equal(net(visual, spectral, empty, torch.tensor([1, 1])), visual)
    mixed = HistoryState(make_entry(visual, spectral, box, box, torch.tensor([-1, 99])))
    mixed_out = net(visual, spectral, mixed, torch.tensor([1, 1]))
    assert torch.equal(mixed_out[1], visual[1])
    assert torch.isfinite(mixed_out).all()


def test_geometry_roundtrip_and_roi():
    boxes = torch.tensor([[.2, .3, .7, .9]])
    extent = torch.tensor([[.1, .2, .8, .95]])
    assert torch.allclose(crop_to_image(image_to_crop(boxes, extent), extent), boxes)
    grid = torch.arange(64, dtype=torch.float32).reshape(1, 1, 8, 8).requires_grad_()
    pooled = roi_grid_pool(grid, torch.tensor([[0., 0., 1., 1.]]), 2)
    assert pooled.shape == (1, 4, 1)
    assert torch.allclose(pooled.flatten(), torch.tensor([13.5, 17.5, 45.5, 49.5]))
    pooled.sum().backward()
    assert torch.isfinite(grid.grad).all() and grid.grad.count_nonzero() > 0
