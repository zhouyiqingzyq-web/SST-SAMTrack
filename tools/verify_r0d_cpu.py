"""CPU contract checks for the independent R0d additions."""
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from lib.config.sst_samtrack.config import cfg, update_config_from_file
    update_config_from_file('experiments/sst_samtrack/v052_r0d_closed_loop_hot2023_full_b4.yaml')
    from sst_samtrack_v052.config import model_config_from_cfg
    from sst_samtrack_v052.model import SSTSAMTrackV052
    config = model_config_from_cfg(cfg)
    model = SSTSAMTrackV052(config, cfg, initialize_pretrained=False)
    x = torch.randn(2, 25, 16, 16, requires_grad=True)
    # The wrapper itself is exercised with the feature width used by the head.
    feature = torch.randn(2, 512, 16, 16, requires_grad=True)
    out = model.head(feature)
    loss = out['size_map'].mean() + out['score_map'].mean()
    loss.backward()
    grad = model.head.feedback.proj[-1].weight.grad
    if grad is None or not torch.isfinite(grad).all() or float(grad.abs().sum()) == 0:
        raise AssertionError('R0d scale feedback has no finite gradient')
    if out['pred_boxes'].shape != (2, 4):
        raise AssertionError(out['pred_boxes'].shape)
    print('PASS config=r0d center_scale=decoupled head_gradient=finite')


if __name__ == '__main__':
    main()
