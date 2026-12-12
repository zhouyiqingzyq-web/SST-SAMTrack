"""Isolated checks for the new box-free v0.4 topology."""
import torch
import unittest

from sst_samtrack_v04.spectral import ImplicitTCSAV04
from sst_samtrack_v04.implicit_temporal import ImplicitQueryTemporal, TemporalHistory


def check_implicit_template_condition_reuses_masked_native_windows(bands):
    torch.manual_seed(4)
    module = ImplicitTCSAV04(attention_depth=1).train()
    image = torch.rand(1, 25, 32, 32)
    valid = torch.arange(25)[None] < bands
    image[:, bands:] = float("nan")
    state = module.encode_template(image, valid, torch.tensor([0]))
    assert state.query.shape == (1, 128)
    assert torch.isfinite(state.query).all()
    assert state.native.shape == (1, 4, 128)
    assert torch.all(state.group_weights[:, :, :, bands:] == 0)
    assert torch.allclose(state.group_weights.sum(-1), torch.ones_like(state.group_weights.sum(-1)))
    windows, window_valid = module.enhanced_native.encode_windows(image, valid)
    query, attention = module.implicit_condition(windows, window_valid)
    assert torch.allclose(query, state.query, atol=1e-6)
    assert torch.allclose(attention.sum(-1), torch.ones(1), atol=1e-6)
    changed = image.clone()
    changed[:, :bands] += .1
    other = module.encode_template(changed, valid, torch.tensor([0]))
    assert not torch.allclose(state.query, other.query)
    state.query.square().mean().backward()
    assert module.implicit_condition.score[1].weight.grad.abs().sum() > 0


def check_query_encoder_spectral_response_and_gradients():
    torch.manual_seed(5)
    net = ImplicitQueryTemporal(context_drop=0, history=3).train()
    dense = torch.randn(2, 4, 16, 512, requires_grad=True)
    spectral = torch.randn(2, 4, 16, 128, requires_grad=True)
    visual, spec, attention = net.encoder(dense, spectral, return_attention=True)
    assert visual.shape == (2, 4, 4, 512)
    assert spec.shape == (2, 4, 4, 128)
    assert attention.shape == (2, 4, 4, 16)
    changed = net.encoder(dense, spectral + torch.randn_like(spectral), return_attention=True)[2]
    assert not torch.allclose(attention, changed)
    output, _ = net.joint(dense, spectral)
    assert torch.equal(output[:, 0], dense[:, 0])
    output[:, 1:].square().mean().backward()
    assert net.encoder.visual_query.weight.grad.abs().sum() > 0
    assert net.encoder.spectral_query.weight.grad.abs().sum() > 0
    assert net.encoder.beta_raw.grad.abs().sum() > 0
    assert net.attention.gamma.grad.abs().sum() > 0


def check_prefix_isolation_and_online_equivalence():
    torch.manual_seed(6)
    net = ImplicitQueryTemporal(context_drop=0, history=3).eval()
    dense = torch.randn(2, 4, 16, 512)
    spectral = torch.randn(2, 4, 16, 128)
    ids = torch.arange(4)[None].expand(2, -1)
    with torch.no_grad():
        parallel, _ = net.joint(dense, spectral, ids)
        changed = dense.clone()
        changed[:, 3] += 10
        other, _ = net.joint(changed, spectral, ids)
        assert torch.equal(parallel[:, :3], other[:, :3])
        history = TemporalHistory()
        for slot in range(4):
            out, token = net.online(dense[:, slot], spectral[:, slot], history,
                                    ids[:, slot])
            result = out.flatten(2).transpose(1, 2)
            assert torch.allclose(result, parallel[:, slot], atol=1e-5, rtol=1e-4)
            history = net.append(history, token[0], token[1], ids[:, slot])
        assert len(history.recent) == 3
        assert all(not entry.visual.requires_grad for entry in history.recent)


def check_empty_and_duplicate_context_are_exact_identity():
    torch.manual_seed(7)
    net = ImplicitQueryTemporal(context_drop=0, history=3).eval()
    dense = torch.randn(2, 4, 16, 512)
    spectral = torch.randn(2, 4, 16, 128)
    ids = torch.zeros(2, 4, dtype=torch.long)
    with torch.no_grad():
        out, _ = net.joint(dense, spectral, frame_ids=ids)
        assert torch.equal(out, dense)
        empty, _ = net.online(dense[:, 0], spectral[:, 0], TemporalHistory(), ids[:, 0])
        assert torch.equal(empty.flatten(2).transpose(1, 2), dense[:, 0])


def check_partial_batch_validity_and_history_zero():
    torch.manual_seed(8)
    dense = torch.randn(2, 4, 16, 512)
    spectral = torch.randn(2, 4, 16, 128)
    valid = torch.tensor([[True, True, True, True], [True, False, False, False]])
    net = ImplicitQueryTemporal(context_drop=0, history=3).eval()
    with torch.no_grad():
        out, _ = net.joint(dense, spectral, search_valid=valid)
        assert torch.equal(out[1], dense[1])
        assert torch.equal(out[:, 0], dense[:, 0])
        zero = ImplicitQueryTemporal(context_drop=0, history=0).eval()
        no_history, _ = zero.joint(dense, spectral)
        assert torch.equal(no_history, dense)


def check_bfloat16_query_attention_is_finite():
    net = ImplicitQueryTemporal(context_drop=0, history=3).eval()
    dense = torch.randn(1, 2, 16, 512)
    spectral = torch.randn(1, 2, 16, 128)
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        visual, native, attention = net.encoder(dense, spectral, return_attention=True)
    assert torch.isfinite(visual).all() and torch.isfinite(native).all()
    assert torch.isfinite(attention).all()
    assert attention.dtype == torch.float32


class ImplicitRevisionTests(unittest.TestCase):
    def test_template_spectral_domains(self):
        for bands in (15, 16, 25):
            with self.subTest(bands=bands):
                check_implicit_template_condition_reuses_masked_native_windows(bands)

    def test_query_and_gradients(self):
        check_query_encoder_spectral_response_and_gradients()

    def test_prefix_online_equivalence(self):
        check_prefix_isolation_and_online_equivalence()

    def test_empty_history_identity(self):
        check_empty_and_duplicate_context_are_exact_identity()

    def test_partial_batch_and_zero_history(self):
        check_partial_batch_validity_and_history_zero()

    def test_bfloat16_query(self):
        check_bfloat16_query_attention_is_finite()


if __name__ == "__main__":
    unittest.main()
